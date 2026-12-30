"""Multiaxial fatigue tests of plain and notched metals from three open records, fetched at
run time, against which the criteria of :mod:`morphogen.homogenization.fatigue` are set: at
their fatigue limits (:func:`limit_errors`) and in finite life (:func:`life_ratios`).

**The benchmark of COST Action CA23109** (FABER, working group 4.3; Morettini, Chiocca &
Janssens 2026, Zenodo record 23083493, doi:10.5281/zenodo.23083493, CC BY 4.0): twelve
workbooks, one per material (:data:`COST_FILES`), each with a sheet *Summary* (the static
properties of the batches and their fatigue limits in fully reversed tension and torsion)
and a sheet *Dataset*, one row per test: its source, its specimen, its life and whether it
ran out, its geometry, notched or not, and the stresses of its cycle at the surface: the
mean and the amplitude of the axial stress ``σ_x`` (from an axial load or from bending),
of the second normal stress ``σ_y`` (the record's *radial* stress, the hoop stress of an
internal pressure) and of the shear stress ``τ_xy`` of the torsion, each a sinusoid with
its phase (degrees, behind the axial one) and its frequency (:func:`cost_tests`). The
cycle of a test is that of its stresses over the common period of its sinusoids
(:meth:`Test.history`). Read as published, with three exceptions. Two runs of rows have
years and lives that a fill of the spreadsheet incremented one by one (Gough's GGG60,
1950 to 1966 and 10⁷ to 10⁷ + 26 cycles; Heidenreich's 34Cr4, 1.5 × 10⁶ to
1.5 × 10⁶ + 14 cycles): the rows of a specimen of a source are one series, at the life of
its first row. The series of 1992 of 30NCD16 ends with five tests of CX18, their own
tension and torsion (310 and 179 MPa) first, two of which the workbook of CX18 repeats
(whose summary is that of 30NCD16): they are read with CX18, once
(:data:`COST_MOVED`). Gough's tests in the workbook of GGG60 do not hold together
with its summary's limits (those of a nodular cast iron, 275 and 249 MPa, where the tests
reach stress amplitudes near 550 MPa), and Janssens' tests of 316L named non-proportional
have all their phases at 0: both are left out (:data:`COST_EXCLUDED`). A series of limits
without its own fully reversed tension and torsion takes them from the summary of its
workbook, the row of the same publication (:func:`cost_summaries`).

**The tension–torsion tests of Chen et al. (2024)** (Materials Cloud, version 2,
doi:10.24435/materialscloud:2d-bz, CC BY 4.0), compiled from about forty publications:
253 tests under stress control in 8 materials and 914 under strain control in 34, each a
path sampled over its cycle (the axial and the shear stress, MPa; or the axial and the
engineering shear strain) with its life, and the modulus, the tensile and yield strengths
and Poisson's ratio of its material (:func:`chen_tests`; its materials are told apart by
these properties, :data:`CHEN_MATERIALS`). The archive does not hold the paths of 44
tests of 6082-T6 under stress control, which are left out; one name of its table differs
from its file by a digit and is matched by its start. The paths of the work roll steel in
pure tension and torsion are triangles that peak at π/2 times the amplitudes their names
give, and one path of 2198-T8 at 327 MPa where its name gives 275: they are left out of
the finite lives (:data:`CHEN_EXCLUDED`).

**The tests of Karolczuk & Kurek (2025)** (Mendeley Data, doi:10.17632/sfkgmjnf37.1,
CC BY 4.0; the paper doi:10.1016/j.ijfatigue.2025.109023): 313 thin-walled tubes (6 mm
outside, 5 mm inside) of 18Ni300 maraging steel built by laser powder bed fusion, aged,
their surfaces as built, under force and torque control in 22 load paths of constant
amplitude, sinusoidal axial
and shear stresses in phase or a quarter of a cycle apart, fully reversed or with means
(:func:`karolczuk_tests`). The record is one workbook (:data:`KAROLCZUK_FILE`), one sheet,
one row per test: *Label* (the test's number within its path), *phase shift* (degrees,
0 or 90: that of the shear stress, the axial one at 0), *Sig_a, MPa* and *Sig_m, MPa*
(the amplitude and the mean of the axial stress), *R_sig* (its ratio, ``-`` without
one), *Tau_a, MPa*, *Tau_m, MPa* and *R_tau* (the same of the shear stress), *Nexp,
cycles* (the life), *Crack?* (1 or 0) and *Load path* (1 to 22). A test's family is its
path (``"path 7"``), its specimen its path and its label (``"7-18"``). The stresses are
the tube's nominal ones as the record gives them, and its columns are amplitudes, not
ranges: each ratio ``R = (m - a) / (m + a)`` of its rows agrees with its mean ``m`` and
amplitude ``a`` within 1e-9 (a range in place of ``a`` would give ``R = -0.2`` where the
paths at ``R = -0.5`` hold ``m = a / 3``). The record gives no frequency: the two stresses
of a test share one. Its description gives the complete fracture (separation) of the
specimen as the end of the tests, but nine tests hold ``Crack? = 0`` at 2.5 × 10⁶ to
1.4 × 10⁷ cycles, the longest lives of their paths: they are read as run-outs. The two
run-outs of path 21 hold a ratio of the shear to the axial amplitude of 0.513 and 0.515
where the path's eight other tests hold 0.494: read as given. Mendeley Data serves its
files behind a JavaScript challenge that a script does not pass (December 2026): the same
file, checked by the SHA-256 sum Mendeley publishes, is then fetched from a copy on
GitHub (:data:`KAROLCZUK_URLS`). The fully reversed tensions (path 1) and torsions
(path 2) give the two S–N curves of the criteria, the repeated tensions (path 7,
``R = 0``) that of Sines.

**Fatigue limits** (:func:`limit_errors`). A series whose tests all ran out at one life
holds combinations of stresses at the fatigue limit: its fully reversed tension (or
bending) and torsion give the two limits that calibrate each criterion, its repeated
tension (from zero), where it has one, that of Sines. The error index of a criterion on a
test is its equivalent stress over its limit, less one (Papadopoulos et al. 1997): 0 for a
criterion that sees the test exactly at its limit, negative where it would let the test
fail at a stress the test survived, the unsafe side.

**Finite lives** (:func:`life_ratios`). For each series of finite lives, the S–N curves of
its fully reversed tests in tension (or bending) and in torsion, and of its repeated
tensions where it has them, are fitted with their run-outs kept
(:func:`~morphogen.homogenization.sn_curves.fit_sn`); each criterion in finite life on
the medians of its two curves (:class:`~morphogen.homogenization.fatigue.FiniteLife`)
predicts the lives of the tests that did not give them, counted in cycles of their
slowest sinusoid, and the ratio of the predicted to the measured life tells it apart.

**Strain–life** (:func:`strain_life_ratios`). The tests of Chen et al. under strain control
are set against the criteria of strain of :mod:`morphogen.homogenization.strain_life`: each
material's strain–life curve fitted on its own fully reversed uniaxial tests (the strains
alone, the archive giving no stresses), a von Mises plasticity whose stabilized cycles
follow the cyclic curve those constants imply, driven at a material point by the axial and
shear strains of each other test over a few periods (the hoop and radial stresses free, as
in a thin tube), the strains and stresses of its last period judged. The archive's lives of
the tests of Pejkowski & Skibicki (2019; X5CrNi18-10, E355, CuZn37, PA38-T6) are twice
those their paper's tables give: reversals. A factor common to the tests of a material
cancels, its curve being fitted on its own lives.
"""

from __future__ import annotations

import hashlib
import math
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from morphogen.homogenization.fatigue import CRITERIA, FiniteLife, criterion_from_config
from morphogen.homogenization.sn_curves import fit_sn
from morphogen.validation.alsi_foam import USER_AGENT, read_xlsx

#: The Zenodo record of the benchmark of COST CA23109, its DOI and its licence
COST_RECORD = 23083493
COST_DOI = "10.5281/zenodo.23083493"
COST_URL = "https://zenodo.org/api/records/23083493/files/{}/content"
#: The workbooks of the benchmark: their size in bytes and the MD5 sum that Zenodo publishes
COST_FILES = {
    "25CrMo4.xlsx": (273414, "997019235a4ea43a11f2cb4d4aa3a167"),
    "30NCD16.xlsx": (216882, "44f80f279d02c8db2c68c950a9ddd7df"),
    "34Cr4.xlsx": (279267, "485ff266577a06a8c9b6b7809630588c"),
    "42CrMo4_QT.xlsx": (366310, "bc0fa233075d42c9260e6d4ea5925209"),
    "982FA.xlsx": (124347, "491d721793d1bb9efc6b17e909aaa026"),
    "AISI316L.xlsx": (196182, "51aa35ab5c45e4229b098815f2f6da13"),
    "CX18.xlsx": (92049, "00025ca7e3e6d46bd10ace29afb83f7d"),
    "En3B.xlsx": (520047, "edc105fe80867800a20cf46cb1ce5082"),
    "GGG60.xlsx": (157987, "7cb48c947ea95a83d038ccae6bb5de30"),
    "GJS600.xlsx": (629906, "92403614081a455e4f1c8e544d92c762"),
    "S65A.xlsx": (62365, "b71859a35b191c70f9a335f848cbf0e9"),
    "Ti6Al4V.xlsx": (349267, "187e1451c339a732b7d01b5cc86e2ce0"),
}
#: Rows of a series of a workbook (its name, the reference of the publication) that are another
#: workbook's, from the row of the series given on: read with that workbook, once
COST_MOVED = {("30NCD16.xlsx", "10.1016/0142-1123(92)90087-S"): ("CX18.xlsx", 10)}
#: Tests left out, by workbook and the starts of their reference and of the family of their
#: specimens, with the reason
COST_EXCLUDED = {
    ("GGG60.xlsx", "Gough", ""): "the tests do not hold together with the limits of the summary",
    ("AISI316L.xlsx", "10.1016/j.ijfatigue.2017", "Non_prop"): "named non-proportional, "
    "recorded with all their phases at 0",
}


def _excluded(test: Test) -> str:
    """The reason why a test is left out (:data:`COST_EXCLUDED`, :data:`CHEN_EXCLUDED`), or
    an empty string."""
    if test.source == "cost":
        for (book, start, family), reason in COST_EXCLUDED.items():
            if (f"{test.material}.xlsx" == book and test.reference.startswith(start)
                    and test.family.startswith(family)):  # fmt: skip
                return reason
    elif test.source == "chen":
        for (material, start), reason in CHEN_EXCLUDED.items():
            if test.material == material and test.specimen.startswith(start):
                return reason
    return ""


#: The record of Chen et al. (2024) on Materials Cloud (version 2), its DOI and its archive
CHEN_DOI = "10.24435/materialscloud:2d-bz"
CHEN_ARCHIVE = "A Deep Learning Dataset for Metal Multiaxial Fatigue Life Prediction.zip"
CHEN_URL = ("https://archive.materialscloud.org/records/bdezc-6ph93/files/"
            "A%20Deep%20Learning%20Dataset%20for%20Metal%20Multiaxial%20Fatigue%20Life"
            "%20Prediction.zip?download=1")  # fmt: skip
#: Its size in bytes and its MD5 sum, as Materials Cloud publishes them
CHEN_SIZE, CHEN_MD5 = 1929410, "e5c8588f0589616213adfd36d066d2a3"
#: The DOI of the record of Karolczuk & Kurek (2025) on Mendeley Data (version 1)
KAROLCZUK_DOI = "10.17632/sfkgmjnf37.1"
#: The DOI of the paper of Karolczuk & Kurek (2025)
KAROLCZUK_PAPER = "10.1016/j.ijfatigue.2025.109023"
#: The workbook of the record of Karolczuk & Kurek (2025)
KAROLCZUK_FILE = "MS1_FatigueData.xlsx"
#: Its size in bytes and its SHA-256 sum, as Mendeley Data publishes them
KAROLCZUK_SIZE = 32389
KAROLCZUK_SHA256 = "b8d8970ea0571f0d0f0a94068bcdb3624a35fb0af4342842cd343c7848a9bcb5"
#: Where it is fetched from, in turn: Mendeley Data, then a copy of the same file on GitHub
#: (the repository halidcan/fatlas at its commit 019a909), both checked by that sum
KAROLCZUK_URLS = (
    "https://data.mendeley.com/public-files/datasets/sfkgmjnf37/files/"
    "0c85aa20-a8fb-431c-8dbd-9e3ba4946590/file_downloaded",
    "https://raw.githubusercontent.com/halidcan/fatlas/019a909d12237107e53ab10663be6811a6db5844"
    "/data/external/karolczuk2025_18ni300/MS1_FatigueData.xlsx",
)
#: The material of its tests
KAROLCZUK_MATERIAL = "18Ni300 (LPBF)"
LICENCE = "CC BY 4.0"
#: The sources of the tests
SOURCES = (
    "G. Morettini, A. Chiocca, K. Janssens (2026), Multiaxial Fatigue Dataset for Benchmark "
    "and Verification of Multiaxial Criteria (COST Action CA23109 - WG4.3 - Fatigue "
    "Estimation. Load Multiaxiality Effect), Zenodo, doi:10.5281/zenodo.23083493, CC BY 4.0",
    "S. Chen, Y. Bai, X. Zhou, A. Yang (2024), A deep learning dataset for metal multiaxial "
    "fatigue life prediction, Materials Cloud Archive 2024.155, "
    "doi:10.24435/materialscloud:2d-bz, CC BY 4.0",
    "A. Karolczuk, A. Kurek (2025), Data for: Machine learning insight into the mean stress "
    "impact on fatigue life of additively manufactured 18Ni300 maraging steel under various "
    "multiaxial stress paths, Mendeley Data, V1, doi:10.17632/sfkgmjnf37.1, CC BY 4.0; the "
    "paper: Int. J. Fatigue 198 (2025) 109023, doi:10.1016/j.ijfatigue.2025.109023",
)
#: Tests of Chen et al. (2024) left out of the finite lives (by material, and the start of the
#: names of their paths: all when empty), with the reason
CHEN_EXCLUDED = {
    ("5% Cr work roll steel", ""): "its paths in pure tension and torsion peak at pi/2 times "
    "the amplitudes of their names",
    ("2198-T8", "2198-T8-1-275"): "its path peaks at 327 MPa, its name gives 275",
}
#: The materials of Chen et al. (2024) by their properties (modulus in GPa, tensile and yield
#: strengths in MPa, Poisson's ratio, rounded to six decimals), as its table gives them, with
#: their names
CHEN_MATERIALS = {
    (197.0, 1400.0, 900.0, 0.3): "5% Cr work roll steel",
    (203.0, 1177.0, 1105.0, 0.3): "30CrMnSiA",
    (73.4, 495.0, 330.0, 0.343): "2024-T3",
    (71.1, 608.8, 546.3, 0.33): "2198-T8",
    (69.4, 343.0, 301.0, 0.3): "6082-T6",
    (72.0, 560.0, 504.0, 0.306): "7075-T651",
    (73.0, 545.0, 400.0, 0.33): "LY12CZ",
    (208.6, 731.0, 418.0, 0.295652): "SM45C",
    (193.0, 605.0, 310.0, 0.3): "1Cr18Ni9Ti",
    (212.5, 544.5, 324.4, 0.31): "16MnR",
    (206.0, 610.0, 370.0, 0.3): "45 steel",
    (183.0, 650.0, 325.0, 0.10507): "304 stainless steel",
    (208.0, 591.0, 489.0, 0.3): "410 stainless steel",
    (205.0, 652.0, 382.0, 0.29): "1045 HR",
    (69.0, 310.0, 276.0, 0.3): "6061-T6",
    (71.7, 561.0, 501.0, 0.306): "7075-T651 (strain)",
    (193.0, 610.0, 272.0, 0.3): "AISI 316L",
    (68.0, 340.0, 169.0, 0.33): "5083",
    (44.8, 298.0, 244.0, 0.325444): "AZ31B",
    (43.3, 279.0, 192.0, 0.320122): "AZ61A",
    (118.0, 1080.0, 910.0, 0.37): "BT9",
    (203.0, 463.0, 307.0, 0.3): "SA 333 Gr.6",
    (108.21, 418.23, 367.75, 0.305623): "CP-Ti",
    (132.0, 366.0, 138.0, 0.33): "CuZn37",
    (196.4, 375.4, 247.8, 0.3): "E235",
    (208.6, 473.0, 318.4, 0.29): "E355",
    (146.0, 1150.0, 1000.0, 0.33): "GH4169 (650 °C)",
    (146.93456, 490.0, 268.0, 0.5): "Haynes 188 (760 °C)",
    (210.0, 520.0, 355.0, 0.3): "HRB335",
    (209.0, 1445.3125, 1160.0, 0.3): "Inconel 718",
    (210.0, 316.0, 210.0, 0.40374): "mild steel",
    (68.3, 229.1, 191.5, 0.35): "PA38-T6",
    (112.0, 558.0, 475.0, 0.4): "pure Ti",
    (206.0, 412.0, 235.0, 0.304): "Q235B",
    (186.0, 770.0, 496.0, 0.28): "S45C",
    (200.0, 588.0, 251.0, 0.3): "S347",
    (208.5, 643.0, 500.0, 0.3): "S460N",
    (196.0, 1103.0, 951.0, 0.273): "SNCM630",
    (108.4, 1054.0, 942.5, 0.25): "TC4 (Ti-6Al-4V)",
    (200.8, 654.4, 265.0, 0.29): "X5CrNi18-10",
    (44.3, 284.0, 220.7, 0.310651): "ZK60",
}


# -- fetching ----------------------------------------------------------------------------------


#: The sums the records publish, by the name of their algorithm in :mod:`hashlib`
_SUMS = {"md5": "MD5", "sha256": "SHA-256"}


def _digest(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, path: Path, size: int, digest: str, timeout: float,
              algorithm: str = "md5") -> Path:  # fmt: skip
    """The file of ``url`` at ``path``, kept where it is already there with the ``size`` and
    the sum ``digest`` (by ``algorithm``) that its record publishes, downloaded otherwise and
    checked by them. A repository offline for maintenance may send a page that says so, with
    the status 200: a :class:`ConnectionError`, as for a server that cannot be reached."""
    if path.is_file() and path.stat().st_size == size and _digest(path, algorithm) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.download")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as reply, open(tmp, "wb") as handle:
        for block in iter(lambda: reply.read(1 << 20), b""):
            handle.write(block)
    if tmp.stat().st_size != size or _digest(tmp, algorithm) != digest:
        with open(tmp, "rb") as handle:
            sent = handle.read(1 << 16).lstrip().lower()
        tmp.unlink()
        if sent.startswith((b"<!doctype html", b"<html")) and b"maintenance" in sent:
            raise ConnectionError(f"{path.name}: its server is offline for maintenance")
        raise OSError(f"{path.name}: its size or {_SUMS[algorithm]} sum is not the one the "
                      "record publishes")  # fmt: skip
    return tmp.replace(path)


def fetch_cost(directory, names=None, *, timeout: float = 120.0) -> dict[str, Path]:
    """The workbooks ``names`` of the benchmark of COST CA23109 (by default all of
    :data:`COST_FILES`) in ``directory``, downloaded where missing or where their MD5 sum is
    not Zenodo's: their paths by name."""
    folder = Path(directory)
    names = list(COST_FILES) if names is None else ([names] if isinstance(names, str) else names)
    out = {}
    for name in names:
        if name not in COST_FILES:
            raise ValueError(f"{name}: not a workbook of the record {COST_RECORD}")
        size, md5 = COST_FILES[name]
        out[name] = _download(COST_URL.format(name), folder / name, size, md5, timeout)
    return out


def fetch_chen(directory, *, timeout: float = 120.0) -> Path:
    """The archive of Chen et al. (2024) in ``directory``, downloaded where missing or where
    its MD5 sum is not the record's: its path."""
    return _download(CHEN_URL, Path(directory) / CHEN_ARCHIVE, CHEN_SIZE, CHEN_MD5, timeout)


def fetch_karolczuk(directory, *, timeout: float = 120.0) -> Path:
    """The workbook of Karolczuk & Kurek (2025) in ``directory``, downloaded where missing or
    where its SHA-256 sum is not the record's: from Mendeley Data or, where it does not
    serve the file, from the copy of :data:`KAROLCZUK_URLS`; its path."""
    path = Path(directory) / KAROLCZUK_FILE
    failures = []
    for url in KAROLCZUK_URLS:
        try:
            return _download(url, path, KAROLCZUK_SIZE, KAROLCZUK_SHA256, timeout, "sha256")
        except OSError as exc:  # refused, unreachable, or not the record's file
            failures.append(f"{url}: {exc}")
    raise OSError(f"{KAROLCZUK_FILE}: served by none of its hosts\n" + "\n".join(failures))


# -- the tests ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave:
    """A component of a cycle, ``mean + amplitude sin(2π frequency t + phase)``: the phase in
    degrees, the frequency in any unit common to the components of a test."""

    mean: float = 0.0
    amplitude: float = 0.0
    phase: float = 0.0
    frequency: float = 1.0

    def at(self, time) -> np.ndarray:
        angle = 2.0 * math.pi * self.frequency * np.asarray(time) + math.radians(self.phase)
        return self.mean + self.amplitude * np.sin(angle)


@dataclass(frozen=True)
class Test:
    """A fatigue test: the record it comes from (``source``: ``"cost"``, ``"chen"`` or
    ``"karolczuk"``), its ``material``, the publication of its ``reference``, the ``family``
    of its specimens within it (in Karolczuk & Kurek's record, its load path), its
    ``specimen``, its life (``cycles``, or those after which it was stopped when
    ``runout``), whether its specimen is ``notched`` and its axial stress from ``bending``;
    its cycle: the sinusoids ``axial`` (``σ_x``), ``hoop`` (``σ_y``) and ``shear``
    (``τ_xy``), or a ``path`` sampled over it (steps x 2: the axial and the shear stress, or
    under ``control="strain"`` the axial and the engineering shear strain); and the
    ``properties`` of its material that the record gives."""

    source: str
    material: str
    reference: str
    family: str
    specimen: str
    cycles: float
    runout: bool = False
    notched: bool = False
    bending: bool = False
    axial: Wave = Wave()
    hoop: Wave = Wave()
    shear: Wave = Wave()
    path: np.ndarray | None = field(default=None, repr=False, compare=False)
    control: str = "stress"
    properties: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def series(self) -> tuple[str, str, str]:
        """The tests read together: those of a material in one publication."""
        return self.source, self.material, self.reference

    def _waves(self):
        return [w for w in (self.axial, self.hoop, self.shear) if w.amplitude != 0.0]

    @property
    def blocks(self) -> int:
        """The cycles of the slowest sinusoid in the common period of the test's sinusoids
        (1 when they all have one frequency): its life counts those cycles, and a criterion
        that judges the common period as one cycle divides it by this number."""
        waves = self._waves()
        if self.path is not None or not waves:
            return 1
        slowest = min(w.frequency for w in waves)
        ratios = [Fraction(w.frequency / slowest).limit_denominator(64) for w in waves]
        return math.lcm(*(r.denominator for r in ratios))

    def history(self, steps: int = 72) -> np.ndarray:
        """The stresses of its cycle (steps x 6, Voigt 11 22 33 23 31 12: ``σ_x``, ``σ_y`` and
        ``τ_xy`` at the surface), over the common period of its sinusoids with ``steps`` per
        cycle of the fastest; its sampled path as it is."""
        if self.path is not None:
            if self.control != "stress":
                raise ValueError(f"{self.specimen}: a test under strain control has no stresses")
            out = np.zeros((self.path.shape[0], 6))
            out[:, 0], out[:, 5] = self.path[:, 0], self.path[:, 1]
            return out
        waves = self._waves()
        if not waves:
            out = np.zeros((2, 6))
            out[:, 0], out[:, 1], out[:, 5] = self.axial.mean, self.hoop.mean, self.shear.mean
            return out
        slowest = min(w.frequency for w in waves)
        fastest = max(w.frequency for w in waves) / slowest
        span = self.blocks / slowest
        count = math.ceil(steps * fastest * self.blocks) + 1
        time = np.linspace(0.0, span, count)
        out = np.zeros((count, 6))
        for component, wave in ((0, self.axial), (1, self.hoop), (5, self.shear)):
            out[:, component] = wave.at(time) if wave.amplitude != 0.0 else wave.mean
        return out

    @property
    def proportional(self) -> bool:
        """Whether the alternating part of its cycle keeps its directions: the stresses less
        their means on one line."""
        history = self.history(24) if self.path is None else self._path_history()
        alternating = history - history.mean(axis=0)
        values = np.linalg.svd(alternating, compute_uv=False)
        return bool(values.size < 2 or values[1] <= 1e-6 * max(values[0], 1e-300))

    def _path_history(self) -> np.ndarray:
        out = np.zeros((self.path.shape[0], 6))
        out[:, 0], out[:, 5] = self.path[:, 0], self.path[:, 1]
        return out

    @property
    def uniaxial(self) -> bool:
        """An axial (or bending) test, alone."""
        return self.hoop.amplitude == 0.0 and self.hoop.mean == 0.0 and self._shear_free

    @property
    def _shear_free(self) -> bool:
        if self.path is not None:
            return bool(np.allclose(self.path[:, 1], 0.0))
        return self.shear.amplitude == 0.0 and self.shear.mean == 0.0

    @property
    def torsional(self) -> bool:
        """A torsion test, alone."""
        if self.path is not None:
            return bool(np.allclose(self.path[:, 0], 0.0))
        quiet = self.axial.amplitude == 0.0 and self.axial.mean == 0.0
        return quiet and self.hoop.amplitude == 0.0 and self.hoop.mean == 0.0

    @property
    def amplitudes(self) -> tuple[float, float]:
        """The amplitudes of its axial and its shear stress (or strain)."""
        if self.path is not None:
            spread = 0.5 * (self.path.max(axis=0) - self.path.min(axis=0))
            return float(spread[0]), float(spread[1])
        return self.axial.amplitude, self.shear.amplitude

    @property
    def means(self) -> tuple[float, float]:
        """The means of its axial and its shear stress (or strain), those of their extremes."""
        if self.path is not None:
            centre = 0.5 * (self.path.max(axis=0) + self.path.min(axis=0))
            return float(centre[0]), float(centre[1])
        return self.axial.mean, self.shear.mean

    @property
    def asynchronous(self) -> bool:
        """Whether its components cycle at different frequencies: of its sinusoids, or, for a
        sampled path, the upward crossings of their means by its two components."""
        if self.path is None:
            return len({w.frequency for w in self._waves()}) > 1
        counts = []
        for column in self.path.T:
            centred = column - 0.5 * (column.max() + column.min())
            if np.ptp(column) <= 1e-12 * max(np.abs(column).max(), 1e-300):
                continue
            signs = np.sign(centred[np.abs(centred) > 1e-9 * np.ptp(column)])
            counts.append(int(np.sum((signs < 0) & (np.roll(signs, -1) > 0))))  # periodic
        return len(set(counts)) > 1

    @property
    def kind(self) -> str:
        """``"mean stress"`` for a test in tension (or bending) or in torsion alone with a
        mean, ``"proportional"`` or ``"non-proportional"`` for a multiaxial one, ``"uniaxial"``
        or ``"torsion"`` for a fully reversed one."""
        if self.uniaxial or self.torsional:
            if not self.fully_reversed():
                return "mean stress"
            return "uniaxial" if self.uniaxial else "torsion"
        return "proportional" if self.proportional else "non-proportional"

    def fully_reversed(self, tolerance: float = 0.02) -> bool:
        """Whether its means are nought (within ``tolerance`` of its amplitudes)."""
        amplitudes = np.abs(self.amplitudes)
        return bool(np.all(np.abs(self.means) <= tolerance * max(amplitudes.max(), 1e-300)))


def _number(value) -> float:
    if isinstance(value, bool) or value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return math.nan


def _zero(value) -> float:
    number = _number(value)
    return 0.0 if math.isnan(number) else number


def _yes(value) -> bool:
    return str(value).strip().lower() in ("yes", "y", "true", "1")


def _family(specimen: str) -> str:
    """The family of a specimen: its name without its trailing number."""
    return re.sub(r"[ _]*\d+\s*$", "", str(specimen).strip()) or str(specimen).strip()


def _signature(test: Test) -> tuple:
    return (test.reference, test.axial, test.hoop, test.shear, test.runout)


def cost_tests(directory) -> list[Test]:
    """The tests of the benchmark of COST CA23109 from its workbooks in ``directory``
    (:func:`fetch_cost`), in the order of the workbooks and of their rows; the rows of a
    series that are another workbook's (:data:`COST_MOVED`) read with it, once."""
    tests = _cost_rows(directory)
    out, seen = [], {}
    for test in tests:
        moved = COST_MOVED.get((f"{test.material}.xlsx", test.reference))
        if moved is not None:
            position = seen.get((test.material, test.reference), 0)
            seen[(test.material, test.reference)] = position + 1
            if position >= moved[1]:
                owner = moved[0].removesuffix(".xlsx")
                theirs = {_signature(t) for t in tests if t.material == owner}
                test = replace(test, material=owner)
                if _signature(test) in theirs:
                    continue
        out.append(test)
    return out


def cost_summaries(directory) -> list[dict]:
    """The rows of the sheets *Summary* of the workbooks of COST CA23109 in ``directory``:
    the ``material`` (the workbook), the ``reference`` and the ``authors`` of the
    publication, the fatigue limits in fully reversed ``tension`` and ``torsion`` (NaN where
    not given) and the ``cycles`` at which they are given."""
    out = []
    for name in COST_FILES:
        rows = read_xlsx(Path(directory) / name)["Summary"]
        for row in rows[1:]:
            row = list(row) + [None] * 13
            reference = re.sub(r"\s+", " ", str(row[0] or "")).strip()
            if not reference or reference in ("None", "Average", "Standard deviation") or (
                    reference.startswith("LEGEND")):  # fmt: skip
                continue
            tension, torsion = _number(row[8]), _number(row[9])
            if math.isnan(tension) and math.isnan(torsion):
                continue
            out.append({"material": name.removesuffix(".xlsx"), "reference": reference,
                        "authors": str(row[1] or "").strip(), "tension": tension,
                        "torsion": torsion, "cycles": _number(row[10])})  # fmt: skip
    return out


def _cost_rows(directory) -> list[Test]:
    folder = Path(directory)
    out = []
    for name in COST_FILES:
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"{path}: fetch the record first (fetch_cost)")
        rows = read_xlsx(path)["Dataset"]
        heads = [str(h).strip() if h is not None else "" for h in rows[0]]

        def column(prefix: str, heads=heads, name=name) -> int:
            for index, head in enumerate(heads):
                if head.lower().startswith(prefix.lower()):
                    return index
            raise KeyError(f"{name}: no column {prefix!r}")

        at = {key: column(prefix) for key, prefix in {
            "authors": "Authors", "reference": "Article DOI", "specimen": "Specimen name",
            "cycles": "Number of cycles", "runout": "Run out", "notched": "Notched",
            "phase_r": "Phase RADIAL", "phase_a": "Phase AXIAL", "phase_t": "Phase TORSIONAL",
            "freq_r": "Freq RADIAL", "freq_a": "Freq AXIAL", "freq_t": "Freq TORSIONAL",
            "mean_r": "Mean RADIAL stress", "amp_r": "Amplitude RADIAL stress",
            "mean_a": "Mean AXIAL stress", "amp_a": "Amplitude AXIAL stress",
            "derived": "derived from", "mean_t": "Mean SHEAR stress",
            "amp_t": "Amplitude SHEAR stress"}.items()}  # fmt: skip
        material = name.removesuffix(".xlsx")
        first: dict[tuple, float] = {}
        for row in rows[1:]:
            row = list(row) + [None] * (len(heads) - len(row))
            cycles = _number(row[at["cycles"]])
            if not cycles > 0:
                continue
            reference = re.sub(r"\s+", " ", str(row[at["reference"]] or "")).strip()
            specimen = str(row[at["specimen"]] or "").strip()
            runout = _yes(row[at["runout"]])
            key = (reference, specimen)
            if runout and specimen.upper().startswith("SPECIMEN"):
                # the fills of the spreadsheet: one life for the rows of a specimen
                cycles = first.setdefault(key, cycles)
            frequency = _number(row[at["freq_a"]])
            frequency = frequency if frequency > 0 else 1.0

            def wave(mean, amp, phase, freq, base=frequency, row=row, at=at):
                f = _number(row[at[freq]])
                return Wave(_zero(row[at[mean]]), abs(_zero(row[at[amp]])),
                            _zero(row[at[phase]]), f if f > 0 else base)  # fmt: skip

            out.append(Test(
                source="cost", material=material, reference=reference,
                family=_family(specimen), specimen=specimen, cycles=cycles, runout=runout,
                notched=_yes(row[at["notched"]]),
                bending=str(row[at["derived"]] or "").strip().upper() == "BENDING",
                axial=wave("mean_a", "amp_a", "phase_a", "freq_a"),
                hoop=wave("mean_r", "amp_r", "phase_r", "freq_r"),
                shear=wave("mean_t", "amp_t", "phase_t", "freq_t"),
                properties={"authors": str(row[at["authors"]] or "").strip()},
            ))  # fmt: skip
    return out


def _chen_key(values) -> tuple[float, ...]:
    return tuple(round(float(str(v).replace(" ", "")), 6) for v in values)


def chen_tests(directory, control: str = "stress") -> list[Test]:
    """The tests of Chen et al. (2024) under ``control`` (``"stress"`` or ``"strain"``),
    from its archive in ``directory`` (:func:`fetch_chen`): each its path, its life and the
    properties of its material (``young`` in GPa, ``tensile`` and ``yield`` in MPa,
    ``poisson``); the materials named by :data:`CHEN_MATERIALS`, by the common start of the
    names of their files where it does not name them."""
    if control not in ("stress", "strain"):
        raise ValueError(f"chen_tests: control 'stress' or 'strain', not {control!r}")
    path = Path(directory) / CHEN_ARCHIVE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: fetch the record first (fetch_chen)")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        table = next(n for n in names if n.endswith(f"data_all_{control}-controlled.csv"))
        folder = table.rsplit("/", 1)[0] + ("/All data_Stress/" if control == "stress"
                                            else "/All data_Strain/")  # fmt: skip
        lines = archive.read(table).decode("latin1").splitlines()[1:]
        files = {n[len(folder) :] for n in names if n.startswith(folder) and n != folder}
        rows = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7 or not parts[0]:
                continue
            member = _member(parts[0], files)
            if member is None:  # a path the archive does not hold
                continue
            key = _chen_key(parts[1:5])
            data = archive.read(folder + member).removeprefix(b"\xef\xbb\xbf")
            sampled = np.array([v for v in map(_pair, data.decode("latin1").splitlines())
                                if v is not None], dtype=float)  # fmt: skip
            rows.append((parts[0].removesuffix(".csv"), key, 10.0 ** float(parts[6]), sampled))
    groups: dict[tuple, list[str]] = {}
    for name, key, _, _ in rows:
        groups.setdefault(key, []).append(name)
    names_of = {}
    for key, members in groups.items():
        known = CHEN_MATERIALS.get(key)
        start = re.sub(r"[-_ ]+$", "", _common_start(members)) or members[0]
        names_of[key] = known or start
    out = []
    for name, key, cycles, sampled in rows:
        young, tensile, yielding, poisson = key
        out.append(Test(
            source="chen", material=names_of[key], reference=CHEN_DOI, family=control,
            specimen=name, cycles=cycles, path=sampled, control=control,
            properties={"young": young, "tensile": tensile, "yield": yielding,
                        "poisson": poisson},
        ))  # fmt: skip
    return out


def _member(name: str, files: set[str]) -> str | None:
    """The file of the archive that holds the path of the test ``name``: of that name, or
    the one file whose name starts as it (a digit more: ``178.981csv.csv`` for
    ``178.98csv.csv``); None where the archive holds none."""
    if name in files:
        return name
    stem = name.removesuffix(".csv").removesuffix("csv")
    found = [f for f in files if f.startswith(stem)]
    return found[0] if len(found) == 1 else None


def _pair(line: str) -> tuple[float, float] | None:
    """The first two numbers of a line of a sampled path (None where it has not two)."""
    fields = [v for v in re.split(r"[,;\s]+", line.strip()) if v]
    try:
        return float(fields[0]), float(fields[1])
    except (IndexError, ValueError):
        return None


def _common_start(names: list[str]) -> str:
    start = names[0]
    for name in names[1:]:
        while not name.startswith(start):
            start = start[:-1]
    return start


def karolczuk_tests(directory) -> list[Test]:
    """The tests of Karolczuk & Kurek (2025) from their workbook in ``directory``
    (:func:`fetch_karolczuk`), in the order of its rows: each its axial and shear sinusoids
    (their means and amplitudes in MPa, the phase of the shear in degrees, one frequency),
    its life, run out where the record finds no crack, its load path as its family."""
    path = Path(directory) / KAROLCZUK_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: fetch the record first (fetch_karolczuk)")
    for rows in read_xlsx(path).values():
        heads = [str(h).strip().lower() if h is not None else "" for h in (rows or [[]])[0]]
        if any(head.startswith("load path") for head in heads):
            break
    else:
        raise KeyError(f"{KAROLCZUK_FILE}: no sheet with a column 'Load path'")

    def column(prefix: str) -> int:
        for index, head in enumerate(heads):
            if head.startswith(prefix.lower()):
                return index
        raise KeyError(f"{KAROLCZUK_FILE}: no column {prefix!r}")

    at = {key: column(prefix) for key, prefix in {
        "label": "Label", "phase": "phase shift", "amp_a": "Sig_a", "mean_a": "Sig_m",
        "amp_t": "Tau_a", "mean_t": "Tau_m", "cycles": "Nexp", "crack": "Crack",
        "path": "Load path"}.items()}  # fmt: skip
    out = []
    for row in rows[1:]:
        row = list(row) + [None] * (len(heads) - len(row))
        cycles = _number(row[at["cycles"]])
        if not cycles > 0:
            continue
        loading, label = _number(row[at["path"]]), _number(row[at["label"]])
        out.append(Test(
            source="karolczuk", material=KAROLCZUK_MATERIAL, reference=KAROLCZUK_PAPER,
            family=f"path {loading:g}", specimen=f"{loading:g}-{label:g}", cycles=cycles,
            runout=_number(row[at["crack"]]) == 0.0,
            axial=Wave(_zero(row[at["mean_a"]]), abs(_zero(row[at["amp_a"]]))),
            shear=Wave(_zero(row[at["mean_t"]]), abs(_zero(row[at["amp_t"]])),
                       _zero(row[at["phase"]])),
        ))  # fmt: skip
    return out


# -- the criteria at their limits --------------------------------------------------------------


@dataclass(frozen=True)
class LimitSeries:
    """A series of tests at the fatigue limit (:func:`limit_series`): its ``key`` (record,
    material, reference, family), its ``tests``, the life they all ran out at (``cycles``),
    its limits in fully reversed ``bending`` (or tension) and ``torsion`` and, where it has
    one, in ``repeated`` tension (the largest stress of the cycle from zero), and the tests
    that gave them (``calibration``)."""

    key: tuple[str, str, str, str]
    tests: tuple[Test, ...]
    cycles: float
    bending: float
    torsion: float
    repeated: float | None
    calibration: tuple[Test, ...]


def _pure(tests, kind: str) -> list[Test]:
    found = []
    for test in tests:
        if kind == "torsion" and test.torsional and test.fully_reversed():
            found.append(test)
        elif kind != "torsion" and test.uniaxial and test.axial.amplitude > 0:
            mean, amplitude = test.axial.mean, test.axial.amplitude
            if kind == "bending" and abs(mean) <= 0.02 * amplitude:
                found.append(test)
            if kind == "repeated" and abs(mean - amplitude) <= 0.02 * amplitude:
                found.append(test)
    return found


def limit_series(tests, summaries=()) -> list[LimitSeries]:
    """The series of tests at the fatigue limit among ``tests``: those of a plain specimen
    of one family in one publication that all ran out, calibrated on their own fully
    reversed tension (or bending) and torsion (their mean where they hold several), or
    failing those on the row of ``summaries`` (:func:`cost_summaries`) of the same workbook
    whose reference starts as theirs; but the series of :data:`COST_EXCLUDED`."""
    groups: dict[tuple, list[Test]] = {}
    for test in tests:
        if not test.notched and test.path is None and not _excluded(test):
            groups.setdefault((test.source, test.material, test.reference, test.family),
                              []).append(test)  # fmt: skip
    out = []
    for key, members in groups.items():
        if not all(t.runout for t in members) or len({t.cycles for t in members}) != 1:
            continue
        bending, torsion = _pure(members, "bending"), _pure(members, "torsion")
        repeated = _pure(members, "repeated")
        if bending and torsion:
            limits = (float(np.mean([t.axial.amplitude for t in bending])),
                      float(np.mean([t.shear.amplitude for t in torsion])))  # fmt: skip
        else:
            found = [s for s in summaries if s["material"] == key[1]
                     and s["reference"][:20].lower() == key[2][:20].lower()
                     and np.isfinite(s["tension"]) and np.isfinite(s["torsion"])]  # fmt: skip
            if not found:
                continue
            limits, bending, torsion = (found[0]["tension"], found[0]["torsion"]), [], []
        out.append(LimitSeries(
            key, tuple(members), members[0].cycles, *limits,
            float(np.mean([2.0 * t.axial.amplitude for t in repeated])) if repeated else None,
            tuple(bending + torsion + repeated),
        ))  # fmt: skip
    return out


def _limit_law(name: str, series: LimitSeries):
    if name == "sines":
        if series.repeated is None:
            raise ValueError("Sines: no repeated tension in the series")
        spec = {"criterion": "sines", "torsion": series.torsion, "repeated": series.repeated}
    else:
        spec = {"criterion": name, "bending": series.bending, "torsion": series.torsion}
    return criterion_from_config(spec)


def limit_errors(tests, criteria=CRITERIA, *, summaries=(), steps: int = 72) -> list[dict]:
    """The error index of each criterion of ``criteria`` on each test of the series at the
    fatigue limit among ``tests`` (:func:`limit_series`, with the ``summaries`` of their
    workbooks where they lack their own limits) but those that calibrate them: rows
    of the ``material``, ``reference``, ``specimen``, whether the cycle is ``proportional``,
    the ``criterion`` and its ``index`` (its equivalent stress over its limit, less one);
    where a criterion has no meaning for a series (the ratio of its limits, or no repeated
    tension for Sines), its rows hold its ``reason`` and a NaN index."""
    rows = []
    for series in limit_series(tests, summaries):
        laws = {}
        for name in criteria:
            try:
                laws[name] = _limit_law(name, series)
            except ValueError as exc:
                laws[name] = str(exc)
        for test in series.tests:
            if test in series.calibration:
                continue
            history = test.history(steps)
            proportional = test.proportional
            for name, law in laws.items():
                row = {"material": series.key[1], "reference": series.key[2],
                       "specimen": test.specimen, "proportional": proportional,
                       "kind": test.kind, "summary": not series.calibration,
                       "criterion": name}  # fmt: skip
                if isinstance(law, str):
                    row.update(index=math.nan, reason=law)
                else:
                    row.update(index=float(law.equivalent(history)) / law.limit - 1.0, reason="")
                rows.append(row)
    return rows


# -- the criteria in finite life ---------------------------------------------------------------


def life_ratios(tests, criteria=CRITERIA, *, steps: int = 72, draws: int = 2000) -> list[dict]:
    """The lives that each criterion of ``criteria`` in finite life predicts for the tests of
    the series of finite lives among ``tests`` (the plain specimens of a material in one
    publication, under stress), each series on the median S–N curves of its own fully
    reversed tests in tension (or bending) and torsion, fitted with their run-outs (and of
    its repeated tensions, for Sines, where it has three): for each criterion, rows of the
    tests that did not give its two curves, of the ``material``, ``reference``, ``family``,
    ``specimen``, whether it is ``proportional``, its ``kind``, its measured life
    (``cycles``, and ``runout``), the ``criterion``, the ``predicted`` life and the
    ``ratio`` of the predicted to the measured life; NaN with the ``reason`` where the
    criterion has no meaning for the series."""
    groups: dict[tuple, list[Test]] = {}
    for test in tests:
        if not test.notched and test.control == "stress" and not _excluded(test):
            groups.setdefault(test.series, []).append(test)
    rows = []
    for key, members in groups.items():
        if all(t.runout for t in members):
            continue
        curves, used = {}, {}
        for kind in ("bending", "torsion", "repeated"):
            chosen = _pure_finite(members, kind)
            if len(chosen) < 3 or all(t.runout for t in chosen):
                continue
            stress = [_reference_stress(t, kind) for t in chosen]
            try:
                fit = fit_sn(stress, [t.cycles for t in chosen], [t.runout for t in chosen],
                             draws=draws)  # fmt: skip
            except ValueError:
                continue
            curves[kind] = fit.median
            used[kind] = chosen
        if "bending" not in curves or "torsion" not in curves:
            continue
        lives = np.array([t.cycles for t in members])
        lowest, highest = 0.1 * lives.min(), 100.0 * lives.max()
        laws, calibration = {}, {}
        for name in criteria:
            # the tests of the two curves the criterion is calibrated on, which it does not judge
            pair = ("torsion", "repeated") if name == "sines" and "repeated" in curves else (
                "bending", "torsion")  # fmt: skip
            calibration[name] = [t for kind in pair for t in used[kind]]
            try:
                if name == "sines":
                    if "repeated" not in curves:
                        raise ValueError("Sines: no curve of repeated tension in the series")
                    laws[name] = FiniteLife(name, torsion=curves["torsion"],
                                            repeated=curves["repeated"], lowest=lowest,
                                            highest=highest)  # fmt: skip
                else:
                    laws[name] = FiniteLife(name, bending=curves["bending"],
                                            torsion=curves["torsion"], lowest=lowest,
                                            highest=highest)  # fmt: skip
            except ValueError as exc:
                laws[name] = str(exc)
        for test in members:
            judged = [name for name in laws if test not in calibration[name]]
            if not judged:
                continue
            history = test.history(steps)
            proportional = test.proportional
            for name in judged:
                law = laws[name]
                row = {"material": key[1], "reference": key[2], "family": test.family,
                       "specimen": test.specimen, "proportional": proportional,
                       "kind": test.kind, "cycles": test.cycles, "runout": test.runout,
                       "criterion": name}  # fmt: skip
                if isinstance(law, str):
                    row.update(predicted=math.nan, ratio=math.nan, reason=law)
                else:
                    predicted = float(law.life(history)) * test.blocks
                    reason = "" if np.isfinite(predicted) else (
                        "a life beyond those where the criterion has a meaning"
                        if math.isnan(predicted) else "no failure")  # fmt: skip
                    row.update(predicted=predicted, ratio=predicted / test.cycles, reason=reason)
                rows.append(row)
    return rows


def _strain_history(test: Test, material, blocks: int, steps: int):
    """The strains (tensor components) and stresses of the last of ``blocks`` periods of the
    strain path of ``test`` at a material point of ``material``: the axial and engineering
    shear strains prescribed, the other stresses free; the path resampled to ``steps`` per
    period."""
    from morphogen.homogenization.nonlinear import simulate_point
    from morphogen.homogenization.paths import LoadingPath

    sampled = test.path[:-1] if np.allclose(test.path[0], test.path[-1]) else test.path
    phase = np.linspace(0.0, 1.0, sampled.shape[0], endpoint=False)
    grid = np.linspace(0.0, 1.0, steps, endpoint=False)
    period = np.column_stack([np.interp(grid, phase, sampled[:, c], period=1.0) for c in (0, 1)])
    values = np.zeros((1 + blocks * steps + 1, 6))
    cycle = np.vstack([np.tile(period, (blocks, 1)), period[:1]])
    values[1:, 0], values[1:, 5] = cycle[:, 0], cycle[:, 1]
    times = np.r_[0.0, 1.0 + np.arange(cycle.shape[0]) / steps]
    increments = (4,) + (1,) * (cycle.shape[0] - 1)
    controls = (True, False, False, False, False, True)
    result = simulate_point(material, LoadingPath(tuple(times), values, controls, (), increments))
    strain = np.asarray(result.strain, dtype=float)[-steps - 1 :].copy()
    strain[:, 3:] *= 0.5  # tensor components
    return strain, np.asarray(result.stress, dtype=float)[-steps - 1 :]


def strain_life_ratios(tests, criteria=("smith_watson_topper", "fatemi_socie", "brown_miller"),
                       *, blocks: int = 3, steps: int = 96, s: float = 0.3,
                       counting: str = "block", curves=None) -> list[dict]:  # fmt: skip
    """The lives that the criteria of strain predict for the tests under strain control
    among ``tests`` (:func:`chen_tests` with ``control="strain"``). Each material is
    calibrated on its own fully reversed tests: its strain–life curve on the uniaxial ones
    (or that of ``curves``, a mapping of the materials to their
    :class:`~morphogen.homogenization.strain_life.StrainLife`), its torsion curve on the
    torsion ones where it has three at two lives (von Mises' otherwise), Fatemi and
    Socie's ``k`` on the uniaxial ones (the life of each through the torsion curve, least
    squares on ``log N``); the stresses are those of a material point with the plasticity
    of its cyclic curve (:func:`~morphogen.homogenization.strain_life.cyclic_plasticity`)
    over ``blocks`` periods of the path, ``steps`` per period; Brown and Miller's ``s``;
    the ``counting`` of the cycles. Rows of the ``material``, ``specimen``, ``kind``,
    measured ``cycles``, ``criterion``, ``predicted`` life and ``ratio``, whether the test
    ``calibrated`` the criterion (its uniaxial and, for Fatemi and Socie, torsion tests:
    left out of :func:`summary`), and NaN with the ``reason`` where a material has too few
    uniaxial tests."""
    from scipy import optimize

    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.strain_life import (
        BrownMiller,
        FatemiSocie,
        SmithWatsonTopper,
        StrainLife,
        cyclic_plasticity,
        fit_strain_life,
    )

    groups: dict[tuple, list[Test]] = {}
    for test in tests:
        if test.control == "strain" and test.path is not None:
            groups.setdefault(test.series, []).append(test)
    rows = []
    for key, members in groups.items():
        props = members[0].properties
        modulus, poisson = 1e3 * props["young"], min(props["poisson"], 0.49)
        uniaxial = [t for t in members if t.uniaxial and t.fully_reversed(0.05)]
        torsion = [t for t in members if t.torsional and t.fully_reversed(0.05)]
        curve = None if curves is None else curves.get(key[1])
        reason = ""
        try:
            if curve is None:
                curve = fit_strain_life([t.amplitudes[0] for t in uniaxial],
                                        [t.cycles for t in uniaxial], modulus=modulus,
                                        poisson=poisson)  # fmt: skip
            shear = None
            try:
                shear_modulus = modulus / (2.0 * (1.0 + poisson))
                gammas = [t.amplitudes[1] for t in torsion]
                fitted = fit_strain_life(gammas, [t.cycles for t in torsion],
                                         modulus=shear_modulus)  # fmt: skip
                shear = (shear_modulus, fitted.strength, fitted.exponent, fitted.ductility,
                         fitted.ductility_exponent)  # fmt: skip
            except ValueError:
                pass
            if shear is not None:
                curve = StrainLife(curve.modulus, curve.strength, curve.exponent,
                                   curve.ductility, curve.ductility_exponent, curve.poisson,
                                   shear=shear, cyclic=curve.cyclic)  # fmt: skip
        except ValueError as exc:
            curve, reason = None, str(exc)
        if curve is None:
            for test in members:
                base = {"material": key[1], "specimen": test.specimen, "kind": test.kind,
                        "cycles": test.cycles, "runout": test.runout,
                        "calibrated": False}  # fmt: skip
                rows += [base | {"criterion": n, "predicted": math.nan, "ratio": math.nan,
                                 "reason": reason} for n in criteria]  # fmt: skip
            continue
        material = Material(young=modulus, poisson=poisson, plasticity=cyclic_plasticity(curve))
        histories = {id(t): _strain_history(t, material, blocks, steps) for t in members}
        laws = {}
        for name in criteria:
            if name == "smith_watson_topper":
                laws[name] = SmithWatsonTopper(curve, counting=counting)
            elif name == "brown_miller":
                laws[name] = BrownMiller(curve, s=s, counting=counting)
            elif name == "fatemi_socie":

                def misfit(k, curve=curve, props=props, seen=histories, used=uniaxial):
                    law = FatemiSocie(curve, yield_stress=props["yield"], k=k, counting=counting)
                    lives = np.log10([float(law.life(*seen[id(t)])) for t in used])
                    return float(np.sum((lives - np.log10([t.cycles for t in used])) ** 2))

                k = optimize.minimize_scalar(misfit, bounds=(0.0, 3.0), method="bounded",
                                             options={"xatol": 1e-3}).x  # fmt: skip
                laws[name] = FatemiSocie(curve, yield_stress=props["yield"], k=float(k),
                                         counting=counting)  # fmt: skip
            else:
                raise ValueError(f"strain_life_ratios: no criterion of strain {name!r}")
        for test in members:
            base = {"material": key[1], "specimen": test.specimen, "kind": test.kind,
                    "asynchronous": test.asynchronous, "cycles": test.cycles,
                    "runout": test.runout}  # fmt: skip
            for name, law in laws.items():
                calibrated = (test in uniaxial and curves is None) or (
                    name == "fatemi_socie" and test in uniaxial) or (
                    name == "fatemi_socie" and shear is not None and test in torsion)  # fmt: skip
                predicted = float(law.life(*histories[id(test)]))
                row = base | {"criterion": name, "predicted": predicted,
                              "ratio": predicted / test.cycles, "calibrated": calibrated,
                              "reason": ""}  # fmt: skip
                if name == "fatemi_socie":
                    row["k"] = law.k
                rows.append(row)
    return rows


def _pure_finite(tests, kind: str) -> list[Test]:
    chosen = []
    for test in tests:
        axial, _ = test.amplitudes
        mean_axial, _ = test.means
        if kind == "torsion" and test.torsional and test.fully_reversed():
            chosen.append(test)
        elif kind == "bending" and test.uniaxial and axial > 0 and test.fully_reversed():
            chosen.append(test)
        elif (kind == "repeated" and test.uniaxial and axial > 0
              and abs(mean_axial - axial) <= 0.02 * axial):  # fmt: skip
            chosen.append(test)
    return chosen


def _reference_stress(test: Test, kind: str) -> float:
    axial, shear = test.amplitudes
    return shear if kind == "torsion" else (2.0 * axial if kind == "repeated" else axial)


def summary(rows, *, key: str = "index", by=("criterion", "proportional")) -> list[dict]:
    """The statistics of the ``key`` of ``rows`` (:func:`limit_errors`: ``"index"``;
    :func:`life_ratios`, :func:`strain_life_ratios`: ``"ratio"``, of which the logarithms
    are taken, the run-outs and the tests that calibrated the criterion left out) grouped by
    the fields ``by``: their count, mean and standard deviation (of
    ``log10`` of the ratios), and for the ratios their median and the shares within factors
    of 2 and 3."""
    groups: dict[tuple, list[float]] = {}
    for row in rows:
        value = row.get(key, math.nan)
        if not np.isfinite(value) or (key == "ratio" and row.get("runout")):
            continue
        if row.get("calibrated"):
            continue
        groups.setdefault(tuple(row[b] for b in by), []).append(float(value))
    out = []
    for group, values in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        data = np.asarray(values)
        entry = dict(zip(by, group, strict=True)) | {"count": int(data.size)}
        if key == "ratio":
            logs = np.log10(data)
            entry.update(median=float(10.0 ** np.median(logs)), mean=float(logs.mean()),
                         deviation=float(logs.std(ddof=1)) if data.size > 1 else 0.0,
                         within_2=float(np.mean(np.abs(logs) <= math.log10(2.0))),
                         within_3=float(np.mean(np.abs(logs) <= math.log10(3.0))))  # fmt: skip
        else:
            entry.update(mean=float(data.mean()),
                         deviation=float(data.std(ddof=1)) if data.size > 1 else 0.0,
                         largest=float(np.abs(data).max()))  # fmt: skip
        out.append(entry)
    return out


__all__ = [
    "CHEN_ARCHIVE",
    "CHEN_DOI",
    "CHEN_EXCLUDED",
    "CHEN_MATERIALS",
    "COST_DOI",
    "COST_EXCLUDED",
    "COST_FILES",
    "COST_MOVED",
    "COST_RECORD",
    "KAROLCZUK_DOI",
    "KAROLCZUK_FILE",
    "KAROLCZUK_MATERIAL",
    "KAROLCZUK_PAPER",
    "LICENCE",
    "SOURCES",
    "LimitSeries",
    "Test",
    "Wave",
    "chen_tests",
    "cost_summaries",
    "cost_tests",
    "fetch_chen",
    "fetch_cost",
    "fetch_karolczuk",
    "karolczuk_tests",
    "life_ratios",
    "limit_errors",
    "limit_series",
    "strain_life_ratios",
    "summary",
]
