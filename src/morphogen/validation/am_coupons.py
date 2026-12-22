"""Fatigue tests of additively manufactured coupons from FatigueData-AM2022 (Zhang & Xu
2023), fetched at run time from figshare: the S–N tests of the record (:func:`tests`), those
of one alloy, process, surface and cycle (:func:`select`: by default Ti-6Al-4V melted by laser
on a powder bed, its surface as built, not pressed hot, loaded along its axis at R = 0.1), and
their S–N curves fitted with the run-outs kept, per study and pooled (:func:`strengths`).

**The record.** FatigueData-AM2022 (Zhang & Xu 2023, Scientific Data 10, 249,
doi:10.1038/s41597-023-02150-x, CC BY 4.0) gathers the fatigue tests of additively
manufactured alloys published until the end of 2022, read out of the figures, tables and
texts of the articles by programs and checked by hand: 1,610 S–N datasets of 459 articles,
15,146 tests. Its data are on figshare (article 22337629, version 2,
doi:10.6084/m9.figshare.22337629.v2, whose record states no licence; the article that
describes them is CC BY 4.0) in three files, ``.mat``, ``.json`` and a workbook; morphoGen reads the
workbook (``FatigueData-AM2022.xlsx``, 7 MB, :data:`FILES`), downloaded by :func:`fetch` and
checked against the MD5 sum that figshare publishes, without a spreadsheet library
(:func:`~morphogen.validation.alsi_foam.read_xlsx`). It is never shipped with morphoGen.

**The workbook.** Its sheet *S-N* holds one row per test: the id of its dataset, its life
``N`` (cycles), its stress amplitude ``σa`` (MPa) and a flag, 1 for a run-out (a test
stopped unbroken), 0 for a failure. Its sheet *parameter* holds one row per dataset under two
rows of heads, read by their names (:func:`tests`): the article (title, year, DOI), the
material, the type of additive manufacturing, the direction of the specimen (the angle of its
axis to the building platform), the processing as one text, its steps separated by
semicolons (``"HT 850 C, 2 hour; SURF as-built"``: ``HT`` a heat treatment, ``HIP`` a hot
isostatic pressing, ``NHT`` none, ``SURF`` a treatment of the surface, ``as-built`` none), the
type of test (``"uniaxial"``, ``"uniaxial; resonance"``, ``"rotating bending fatigue"``...),
its temperature, environment, load ratio ``R``, control (force, displacement or strain), the
specimen's description and its stress concentration factor ``Kt``. A load ratio given as a
range (``"0, 0.1"``) is read as unknown (NaN). The ids of the datasets are those of the
workbook, not the order of the JSON file, which holds the same tests but for one article
(doi:10.1016/j.cirp.2022.04.021, R = −1) whose stresses it gives twice as large.

**The stresses.** The record gives each test by its stress amplitude: where an article gives
the largest stress of the cycle (35 % of the record), the record converts it,
``σa = σmax (1 − R) / 2`` (Zhang & Xu 2023, Methods). :attr:`Test.maximum` gives it back,
``σmax = 2 σa / (1 − R)``, the stress that tests at R = 0.1 are compared in; :attr:`Test.mean`
the mean stress.

**What the record assumes.** An entry that an article does not state is given a default: the
surface ``as-built`` and no heat treatment where none is applied, a uniaxial test in air at
25 °C, ``Kt = 1`` and force control where they are not specified (Zhang & Xu 2023). A surface
``as-built`` can thus be one that its article does not describe. For the selection of the
case study of the fatigue of titanium lattices (Ti-6Al-4V, L-PBF, as built, not pressed hot,
axial, R = 0.1), the surfaces were checked in the articles that could be read: as built in Le
et al. (2020), Segurajauregi et al. (2021) and Benedetti et al. (2018), the as-built
condition in the abstract of Bezuidenhout et al. (2020), and Wycisk et al. (2014) and
Greitemeier et al. (2017) are as-built series in a figure of Le et al.; those of Xin et al.
(2022), Macallister & Becker (2022), Bhandari & Gaur (2022) and Lee et al. (2021) could not
be read. At R = −1 the same selection holds 346 tests of 13 studies, whose surfaces were
not checked study by study. The run-outs are those that the record flags, and where markers
overlap in a figure the record holds fewer tests than the article (23 for the 29 as-built
specimens of Le et al. 2020, some of them loaded again after a run-out).

**Read as published, with these exceptions** (:data:`EXCLUDED`). The record means to leave
out the architectured materials, and holds four studies of them in Ti-6Al-4V melted by laser,
whose datasets are left out: the gyroid-sheet scaffolds of Kelly et al. (2021), whose
abstract reports their fatigue in compression, recorded as uniaxial tests of plain
specimens; the specimens of Kelly et al. (2019) whose solid core is wrapped in a porous layer
of 0.5 mm of diamond cells, stressed over their outer section and, as all of that study,
pressed hot at 920 °C (the record gives them no HIP); the lattices of Dallago et al. (2021);
the thin struts of Murchio et al. (2021).

**The strengths** (:func:`strengths`). The tests of each study (its datasets together: the
heat treatments, sizes and directions of its specimens) and all of them pooled are fitted by
:func:`~morphogen.homogenization.sn_curves.fit_sn`, Basquin's law with the run-outs kept as
right-censored lives, in the largest stress of the cycle by default: the median strength at
``cycles`` (10⁶ by default) and the characteristic one, a survival of 95 % read with a
confidence of 75 %. The pooled curve is that of a coupon of any of the studies: its scatter
holds the differences between them.
"""

from __future__ import annotations

import hashlib
import math
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy

from morphogen.homogenization.sn_curves import CHARACTERISTIC, SNFit, fit_sn
from morphogen.validation.alsi_foam import USER_AGENT, read_xlsx

#: The figshare article of the record, its DOI and the DOI of the paper that describes it
ARTICLE = 22337629
DOI = "10.6084/m9.figshare.22337629.v2"
PAPER_DOI = "10.1038/s41597-023-02150-x"
#: The figshare record states no licence; the paper that describes it is CC BY 4.0
LICENCE = "none stated by the figshare record; the paper that describes it is CC BY 4.0"
#: A file of the record is ``URL.format(file id)``
URL = "https://ndownloader.figshare.com/files/{}"
#: The files of the record that morphoGen reads: their figshare id, size in bytes and the MD5
#: sum that figshare publishes
FILES = {"FatigueData-AM2022.xlsx": (41023484, 7044408, "0a7db5fe40892cc420b9ac3713e596ad")}
#: The paper and the data
SOURCES = (
    "Z. Zhang, Z. Xu (2023), Fatigue database of additively manufactured alloys, Scientific "
    "Data 10, 249, doi:10.1038/s41597-023-02150-x, CC BY 4.0",
    "Z. Zhang, Z. Xu (2023), Fatigue Database of Additively Manufactured Alloys, figshare, "
    "dataset, doi:10.6084/m9.figshare.22337629.v2 (no licence stated)",
)
#: The datasets left out, by the DOI of their study and their id in the workbook (None: all
#: the datasets of the study), with the reason
EXCLUDED = {
    ("10.1016/j.addma.2021.101916", None): "gyroid-sheet scaffolds tested in compression "
    "(Kelly et al. 2021), recorded as uniaxial tests of plain specimens",
    ("10.1016/j.msec.2019.01.024", 1061): "solid cores wrapped in a porous layer of diamond "
    "cells, stressed over their outer section, pressed hot (Kelly et al. 2019)",
    ("10.1016/j.msec.2019.01.024", 1062): "solid cores wrapped in a porous layer of diamond "
    "cells, stressed over their outer section, pressed hot (Kelly et al. 2019)",
    ("10.1016/j.ijfatigue.2020.105946", None): "lattices (Dallago et al. 2021)",
    ("10.1016/j.jmbbm.2021.104495", None): "thin struts (Murchio et al. 2021)",
}
#: The types of test read as axial loading (resonant machines included)
AXIAL = ("uniaxial", "uniaxial; resonance")
#: The life at which :func:`strengths` gives the strengths by default
CYCLES = 1.0e6


# -- fetching ----------------------------------------------------------------------------------


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(directory, *, timeout: float = 120.0) -> Path:
    """The workbook of the record in ``directory``, downloaded from figshare where it is
    missing or where its MD5 sum is not figshare's: its path."""
    name = "FatigueData-AM2022.xlsx"
    identifier, size, md5 = FILES[name]
    path = Path(directory) / name
    if path.is_file() and path.stat().st_size == size and _md5(path) == md5:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.download")
    request = urllib.request.Request(URL.format(identifier), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as reply, open(tmp, "wb") as handle:
        for block in iter(lambda: reply.read(1 << 20), b""):
            handle.write(block)
    if tmp.stat().st_size != size or _md5(tmp) != md5:
        tmp.unlink()
        raise OSError(f"{name}: its size or MD5 sum is not the one that figshare publishes")
    return tmp.replace(path)


# -- the tests ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Test:
    """An S–N test of the record: its ``dataset`` (the id of the workbook) and ``study`` (the
    DOI of its article), its life (``cycles``, those after which it was stopped when
    ``runout``) at the stress ``amplitude`` (MPa) and load ``ratio`` R (NaN where the record
    gives none or a range); the ``material``, the ``process`` (the type of additive
    manufacturing) and the ``processing`` (its steps: the kind, ``HT``, ``HIP``, ``NHT`` or
    ``SURF``, and its parameters or method); the ``loading`` (the type of test), the
    specimen's ``kt``, the test's ``temperature`` (°C), ``environment`` and ``control``; the
    specimen's description (``specimen``) and ``direction`` (degrees from the building
    platform, NaN where not given), the ``year`` and the ``title`` of the article."""

    dataset: int
    study: str
    cycles: float
    amplitude: float
    runout: bool
    ratio: float
    material: str = ""
    process: str = ""
    processing: tuple[tuple[str, str], ...] = ()
    loading: str = "uniaxial"
    kt: float = 1.0
    temperature: float = 25.0
    environment: str = "air"
    control: str = "force"
    specimen: str = ""
    direction: float = math.nan
    year: int = 0
    title: str = field(default="", repr=False, compare=False)

    @property
    def maximum(self) -> float:
        """The largest stress of the cycle, ``2 σa / (1 − R)`` (NaN where R is unknown or
        not below 1)."""
        if not self.ratio < 1.0:
            return math.nan
        return 2.0 * self.amplitude / (1.0 - self.ratio)

    @property
    def mean(self) -> float:
        """The mean stress of the cycle, ``σa (1 + R) / (1 − R)``."""
        if not self.ratio < 1.0:
            return math.nan
        return self.amplitude * (1.0 + self.ratio) / (1.0 - self.ratio)

    @property
    def surface(self) -> tuple[str, ...]:
        """The methods of its treatments of the surface, in their order: ``("as-built",)``
        where the record says that none was applied, empty where it gives no step of the
        surface."""
        return tuple(value for kind, value in self.processing if kind == "SURF")

    @property
    def hip(self) -> bool:
        """Whether the specimen was pressed hot (a HIP among its steps or in its process)."""
        return any(kind == "HIP" for kind, _ in self.processing) or "HIP" in self.process


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return re.sub(r"\s+", " ", str(value)).strip()


def _number(value) -> float:
    if isinstance(value, bool) or value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:  # a range, "0, 0.1", or a text
        return math.nan


def _steps(text: str) -> tuple[tuple[str, str], ...]:
    """The steps of the processing of a dataset, ``"HT 850 C, 2 hour; SURF as-built"``."""
    out = []
    for part in str(text or "").split(";"):
        part = part.strip()
        if part:
            kind, _, rest = part.partition(" ")
            out.append((kind.upper(), rest.strip()))
    return tuple(out)


def _heads(row) -> list[str]:
    return [re.sub(r"\s+", " ", str(h)).strip().lower() if h is not None else "" for h in row]


def _column(heads: list[str], start: str, sheet: str) -> int:
    for index, head in enumerate(heads):
        if head.startswith(start):
            return index
    raise KeyError(f"the sheet {sheet!r} of the record has no column {start!r}")


#: The columns of the sheet *parameter* that :func:`tests` reads, by the starts of their heads
_PARAMETERS = {
    "dataset": "dataset id", "title": "title", "year": "year of publication", "doi": "doi",
    "kind": "types of fatigue data", "material": "name of the material",
    "process": "types of am", "direction": "direc", "processing": "processing sequence",
    "loading": "types of fatigue tests", "temperature": "fatigue temperature",
    "environment": "fatigue environment", "ratio": "load ratio", "control": "load control",
    "specimen": "specimens description", "kt": "stress concentration factor",
}  # fmt: skip


def tests(path) -> list[Test]:
    """The S–N tests of the record from its workbook (``path``, or the folder that
    :func:`fetch` filled), in the order of its sheet *S-N*."""
    path = Path(path)
    if path.is_dir():
        path = path / "FatigueData-AM2022.xlsx"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: fetch the record first (fetch)")
    book = read_xlsx(path)
    for sheet in ("S-N", "parameter"):
        if sheet not in book:
            raise KeyError(f"{path.name}: no sheet {sheet!r}")
    rows = book["parameter"]
    head = next((k for k, row in enumerate(rows[:3]) if "dataset id" in _heads(row)), None)
    if head is None:
        raise KeyError(f"{path.name}: the sheet 'parameter' has no column 'dataset id'")
    heads = _heads(rows[head])
    at = {key: _column(heads, start, "parameter") for key, start in _PARAMETERS.items()}
    datasets = {}
    for row in rows[head + 1 :]:
        row = list(row) + [None] * (len(heads) - len(row))
        number = _number(row[at["dataset"]])
        if not math.isfinite(number):
            continue
        year = _number(row[at["year"]])
        datasets[int(number)] = {
            "study": _text(row[at["doi"]]), "title": _text(row[at["title"]]),
            "year": int(year) if math.isfinite(year) else 0, "kind": _text(row[at["kind"]]),
            "material": _text(row[at["material"]]), "process": _text(row[at["process"]]),
            "direction": _number(row[at["direction"]]),
            "processing": _steps(row[at["processing"]]),
            "loading": _text(row[at["loading"]]),
            "temperature": _number(row[at["temperature"]]),
            "environment": _text(row[at["environment"]]), "ratio": _number(row[at["ratio"]]),
            "control": _text(row[at["control"]]), "specimen": _text(row[at["specimen"]]),
            "kt": _number(row[at["kt"]]),
        }  # fmt: skip
    rows = book["S-N"]
    heads = _heads(rows[0])
    columns = [_column(heads, start, "S-N") for start in ("dataset", "life", "stress", "runout")]
    out = []
    for row in rows[1:]:
        row = list(row) + [None] * (len(heads) - len(row))
        number, cycles, amplitude, flag = (_number(row[c]) for c in columns)
        if not (math.isfinite(number) and cycles > 0 and amplitude > 0):
            continue
        data = datasets.get(int(number))
        if data is None:
            raise KeyError(f"{path.name}: the test of row {len(out) + 2} has no dataset")
        if data["kind"] != "sn":
            raise ValueError(f"{path.name}: dataset {int(number)} holds {data['kind']} data")
        fields = {k: v for k, v in data.items() if k != "kind"}
        out.append(Test(dataset=int(number), cycles=cycles, amplitude=amplitude,
                        runout=flag == 1.0, **fields))  # fmt: skip
    return out


def excluded(test: Test, table=None) -> str:
    """The reason why ``test`` is left out by ``table`` (:data:`EXCLUDED` by default), or
    an empty string."""
    for (study, dataset), reason in (EXCLUDED if table is None else table).items():
        if test.study == study and (dataset is None or dataset == test.dataset):
            return reason
    return ""


def select(tests, *, material: str | None = "Ti-6Al-4V", process: str | None = "L-PBF",
           surface: str | None = "as-built", hip: bool | None = False,
           loadings=AXIAL, ratio: float | None = 0.1, plain: bool = True,
           ambient: bool = True, exclude=None) -> list[Test]:  # fmt: skip
    """The tests among ``tests`` of the ``material`` and ``process`` (as the record names
    them), whose treatments of the surface are all ``surface`` (one at least), pressed hot
    or not as ``hip`` says, of a type among ``loadings`` (:data:`AXIAL`), at the load
    ``ratio`` R, of plain specimens (``Kt = 1``) when ``plain``, in air between 15 and 30 °C
    when ``ambient``; but those that ``exclude`` leaves out (:data:`EXCLUDED` by default, an
    empty mapping for none). None for a criterion does not select by it."""
    if isinstance(loadings, str):
        loadings = (loadings,)
    out = []
    for test in tests:
        if material is not None and test.material != material:
            continue
        if process is not None and test.process != process:
            continue
        if surface is not None and (not test.surface or set(test.surface) != {surface}):
            continue
        if hip is not None and test.hip != hip:
            continue
        if loadings is not None and test.loading not in loadings:
            continue
        if ratio is not None and not abs(test.ratio - ratio) <= 1e-9:
            continue
        if plain and test.kt != 1.0:
            continue
        if ambient and not (test.environment == "air" and 15.0 <= test.temperature <= 30.0):
            continue
        if excluded(test, exclude):
            continue
        out.append(test)
    return out


# -- the strengths -----------------------------------------------------------------------------


def _stresses(tests, stress: str) -> np.ndarray:
    if stress not in ("maximum", "amplitude"):
        raise ValueError(f"a stress 'maximum' or 'amplitude', not {stress!r}")
    return np.array([getattr(test, stress) for test in tests], dtype=float)


def fit(tests, *, stress: str = "maximum", cycles: float = CYCLES, draws: int = 4000,
        seed: int = 0) -> SNFit:  # fmt: skip
    """The S–N curve of ``tests`` in their ``stress`` (``"maximum"``, the largest of the
    cycle, or ``"amplitude"``), the run-outs kept
    (:func:`~morphogen.homogenization.sn_curves.fit_sn`), its strengths given at ``cycles``."""
    tests = list(tests)
    return fit_sn(_stresses(tests, stress), [t.cycles for t in tests], [t.runout for t in tests],
                  reference=cycles, draws=draws, seed=seed)  # fmt: skip


@dataclass(frozen=True)
class Strength:
    """The strength at ``cycles`` of a ``group`` of tests (the DOI of a study, or
    ``"pooled"``): their number (``tests``) and that of their ``runouts``, the ``slope`` and
    the ``scatter`` (of ``log10 N``) of their S–N curve, its ``median`` and
    ``characteristic`` strengths (a survival of 95 % with a confidence of 75 %), the
    ``longest`` life among the tests (beyond it, the curve is extrapolated), and the ``fit``;
    NaN with the ``reason`` where the tests cannot be fitted."""

    group: str
    tests: int
    runouts: int
    cycles: float
    slope: float
    scatter: float
    median: float
    characteristic: float
    longest: float
    fit: SNFit | None = field(default=None, repr=False, compare=False)
    reason: str = ""

    def outlasting(self, stress) -> float:
        """The share of the specimens that outlast :attr:`cycles` at ``stress`` (in the
        stress of the fit), on the median curve and the scatter of the group."""
        if self.fit is None:
            return math.nan
        life = self.fit.median.life(float(stress))
        return float(
            scipy.stats.norm.cdf((math.log10(life) - math.log10(self.cycles)) / self.scatter)
        )


def strengths(tests, *, stress: str = "maximum", cycles: float = CYCLES, draws: int = 4000,
              seed: int = 0) -> list[Strength]:  # fmt: skip
    """The strengths at ``cycles`` of the tests of each study among ``tests`` (sorted by
    their DOI), then of all of them pooled (:class:`Strength`), from their S–N curves fitted
    in their ``stress`` with the run-outs kept (:func:`fit`)."""
    tests = list(tests)
    groups: dict[str, list[Test]] = {}
    for test in tests:
        groups.setdefault(test.study, []).append(test)
    out = []
    for group, members in [*sorted(groups.items()), ("pooled", tests)]:
        if not members:
            continue
        count, runouts = len(members), sum(t.runout for t in members)
        longest = max(t.cycles for t in members)
        try:
            curve = fit(members, stress=stress, cycles=cycles, draws=draws, seed=seed)
            median = curve.strength(cycles)
            characteristic = curve.strength(cycles, *CHARACTERISTIC)
        except ValueError as exc:
            out.append(Strength(group, count, runouts, cycles, math.nan, math.nan, math.nan,
                                math.nan, longest, None, str(exc)))  # fmt: skip
            continue
        out.append(Strength(group, count, runouts, cycles, curve.slope, curve.scatter, median,
                            characteristic, longest, curve))  # fmt: skip
    return out


__all__ = [
    "ARTICLE",
    "AXIAL",
    "CYCLES",
    "DOI",
    "EXCLUDED",
    "FILES",
    "LICENCE",
    "PAPER_DOI",
    "SOURCES",
    "URL",
    "Strength",
    "Test",
    "excluded",
    "fetch",
    "fit",
    "select",
    "strengths",
    "tests",
]
