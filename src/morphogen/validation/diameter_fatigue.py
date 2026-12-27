"""The fatigue of 316L printed by laser powder bed fusion against the diameter of the specimen
(Trombley, Birnbaum & Allison 2025): the published analysis found again by the random
fatigue-limit model of :mod:`morphogen.homogenization.random_fatigue_limit`, and what explains
that thinner specimens are stronger, tested by predicting some groups from others.

**The tests.** Specimens of 5.0, 2.5 and 1.5 mm of gauge diameter, built upright and tested as
built at ``R = -1`` and about 20 kHz, stopped at 10⁸ cycles or beyond, 130 according to the
paper; and three groups of eight of 5.0 mm, 75 µm of the surface ground off, the whole contour
(150 µm) ground off, or stress-relieved at 650 °C. The paper (Sci. Rep. 15, 13385, CC BY 4.0)
gives their strengths at 10⁸ cycles, their residual stresses and roughnesses, kept here with
their source (:data:`GROUPS`, :data:`GAUGES`, :data:`RESIDUAL_PROFILES`).

**The data** are dataset 2564 of Materials Commons (doi:10.13011/m3-c93d-z035), whose page
states no licence: they are never shipped with morphoGen. :func:`fetch` downloads the workbooks
that are read here (:mod:`morphogen.validation.materials_commons`; no account), :func:`tests`
reads the tests and :func:`calculator` the fits that the authors saved, without a spreadsheet
library. The record of all the tests holds:

* 129 tests of the as-built groups, and a specimen of 1.5 mm with one cycle at 0 kHz, which is
  no test and is left out, as the authors leave it out of their fits;
* 36 tests of 5.0 mm of two series, ``1VC1`` and ``2VC1``, that neither the paper nor the page
  of the dataset describes (:func:`series`); they are used here only as a check;
* none of the three groups of eight. Their tests are read here off the figures 8 and 9 of the
  paper (:data:`FIGURE_TESTS`): the stresses are those of the plan of tests, the lives good to
  about 2 %. One of the eight specimens without contour cannot be told apart in the figure.

**What the paper's numbers are.** Its "± " after a strength of the random fatigue-limit model is
the standard deviation of the strength over the specimens, not an uncertainty of its mean. Its
staircase values are the mean and the standard deviation of the stresses of the staircase
(:func:`staircase_levels` gives them to the digit), which estimate the mean strength but not its
scatter; :func:`~morphogen.homogenization.random_fatigue_limit.staircase` gives the estimate of
Dixon and Mood. The calculator of the authors (a workbook of Engler-Pinto's) adds the quantiles
of the fatigue limit and of the error at one same probability (:class:`Calculator`), as if a
specimen of high limit had a long life for its limit too, where the model of Pascual and Meeker
(1999) draws them independently: the scatters add up instead of their squares. For the 1.5 mm,
whose fit has no error, the two are the same.

**The explanations** (:func:`explain`), each a prediction of the strength of a group from others:

* *the weakest link* (:func:`weakest_link`): the crevices of the surface that start the cracks
  are the links of a chain. From the fit of one diameter alone, whose scatter gives the Weibull
  modulus, the strength of the others follows from the ratio of their stressed areas
  (:func:`stressed_sizes`), or volumes;
* *the residual stress* (:data:`MEAN_STRESS_LAWS`, :func:`corrected`): the axial stress left at
  the surface, 292, 143 and 69 MPa in the 5.0 mm as built, the 5.0 mm relieved and the 1.5 mm as
  built, is a mean stress. The formulas of Goodman, Gerber and Smith, Watson and Topper, which
  have nothing to fit, predict the last two from the first (Gerber's was added once the other
  two had been seen to overshoot); a line of Haigh through the first two predicts the last
  (:func:`haigh`);
* *both together*: a law of the mean stress, then the ratio of the areas.

Each prediction has an interval at 95 % from those of what it is made of, and is compared with
the measured strength through the interval of their difference (Zou & Donner 2008,
:attr:`Prediction.difference`).

Typical use (the workbooks are fetched once; the profiles of the likelihood take two minutes)::

    from morphogen.validation import diameter_fatigue as df

    tests = df.tests(df.fetch("diameter_fatigue"))
    fits = {f"{d:.1f}": df.fit(df.series(tests, d)) for d in df.GAUGES}
    fits["relieved"] = df.fit(df.FIGURE_TESTS["relieved"])
    for p in df.explain(fits).predictions:
        print(p.explanation, p.source, p.target, p.predicted, p.measured, p.excluded)

Results, limits and what the data cannot tell: docs/theory.md, §389.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special

from morphogen.homogenization.random_fatigue_limit import (
    RandomLimitFit,
    fit_random_limit,
)
from morphogen.validation import materials_commons
from morphogen.validation.alsi_foam import read_xlsx
from morphogen.validation.am_coupons import _column, _heads, _number

#: The dataset on Materials Commons, its DOI and that of the paper
DATASET = 2564
DOI = "10.13011/m3-c93d-z035"
PAPER_DOI = "10.1038/s41598-025-97031-1"
#: The page of the dataset states no licence; the paper is CC BY 4.0
LICENCE = "none stated by the page of the dataset; the paper is CC BY 4.0"
SOURCES = (
    "M. Trombley, A. Birnbaum, J. Allison (2025), The influence of section diameter on the "
    "ultrasonic fatigue response of 316L stainless steel manufactured via laser powder bed "
    "fusion, Scientific Reports 15, 13385, doi:10.1038/s41598-025-97031-1, CC BY 4.0",
    "M. Trombley, A. Birnbaum, J. Allison (2025), Dataset 1 - Concept Laser Samples, Materials "
    "Commons, doi:10.13011/m3-c93d-z035 (no licence stated)",
)
#: The workbooks read here: all the tests, and the fits of the authors by diameter (mm)
TESTS_FILE = "/Fatigue Testing/Data/Fatigue Testing_All Data.xlsx"
CALCULATOR_FILES = {
    d: f"/Fatigue Testing/Data/RFL Analysis_CCV-{d:.1f}.xlsm" for d in (1.5, 2.5, 5.0)
}

#: The life of the strengths (cycles)
CYCLES = 1.0e8
#: Young's modulus, yield stress and tensile strength of the alloy (MPa; the paper, Table 3)
YOUNG, YIELD, TENSILE = 165.0e3, 466.0, 565.0
#: The gauges by diameter (mm): their straight length and the radius of their fillets (Fig. 1)
GAUGES = {5.0: (15.0, 44.0), 2.5: (8.0, 22.0), 1.5: (5.0, 11.0)}
#: The radius of the flanges at the ends of the fillets (mm; Fig. 1)
FLANGE = 7.0


@dataclass(frozen=True)
class Group:
    """A group of specimens of the paper: its ``diameter`` (mm) and ``condition``; its strength
    at 10⁸ cycles by the random fatigue-limit model (``strength``: mean and standard deviation
    over the specimens, MPa) and by the ``staircase`` (mean and standard deviation of its
    stresses), its Tables 7 to 9; the axial ``residual`` stress at the surface (mean, the ± and
    the number of measurements, Table 6; None where not measured); its roughness (``sa``,
    ``sz``, µm, Table 5) and the mean area of the ``defect`` that starts the crack (µm²)."""

    diameter: float
    condition: str
    strength: tuple[float, float]
    staircase: tuple[float, float]
    residual: tuple[float, float, int] | None = None
    sa: float = math.nan
    sz: float = math.nan
    defect: float = math.nan


#: The groups of the paper. Its abstract gives 122.0 ± 32.8 MPa for the 1.5 mm, where its
#: Table 7 has 123.0 ± 26.1: the first is that of the fit saved in the dataset
GROUPS = {
    "5.0": Group(5.0, "as built", (89.5, 5.7), (91.0, 7.0), (292.0, 13.0, 12), 3.93, 37.05),
    "2.5": Group(2.5, "as built", (98.7, 7.0), (97.0, 6.4), None, 3.11, 29.35),
    "1.5": Group(1.5, "as built", (123.0, 26.1), (122.5, 6.6), (69.0, 17.0, 3), 3.38, 32.83),
    "relieved": Group(5.0, "stress relieved", (116.0, 4.9), (115.0, 8.7), (143.0, 11.0, 3)),
    "surface removed": Group(5.0, "surface removed", (170.0, 12.9), (175.0, 5.0), defect=3803.0),
    "contour removed": Group(5.0, "contour removed", (179.0, 3.8), (181.4, 6.4), defect=11335.0),
}
#: The strength of the 1.5 mm in the abstract of the paper (MPa)
ABSTRACT_1_5 = (122.0, 32.8)

#: The tests of the groups of eight: stress (MPa), cycles, stopped unbroken; read off Fig. 8 and
#: Fig. 9 of the paper (CC BY 4.0). Without the contour, one of the eight is hidden in the figure
FIGURE_TESTS = {
    "relieved": (
        (130.0, 1.27e6, False), (120.0, 2.27e6, False), (120.0, 4.04e6, False),
        (110.0, 3.99e6, False), (120.0, 1.27e8, True), (110.0, 1.02e8, True),
        (110.0, 1.53e8, True), (100.0, 1.53e8, True),
    ),
    "surface removed": (
        (210.0, 2.01e6, False), (200.0, 2.12e6, False), (190.0, 2.53e7, False),
        (180.0, 6.27e6, False), (180.0, 4.06e7, False), (170.0, 2.66e6, False),
        (170.0, 1.01e8, True), (170.0, 1.01e8, True),
    ),
    "contour removed": (
        (190.0, 2.79e7, False), (190.0, 3.49e7, False), (180.0, 5.11e7, False),
        (180.0, 1.01e8, False), (180.0, 1.01e8, True), (180.0, 1.37e8, True),
        (170.0, 1.01e8, True),
    ),
}  # fmt: skip
#: The axial residual stress (MPa) at depths (mm) under the surface of a specimen of 5.0 and one
#: of 1.5 mm as built, read off Fig. 5 of the paper to about 5 MPa, the first 0.5 mm; the
#: specimen of 1.5 mm had been broken in fatigue before
RESIDUAL_PROFILES = {
    5.0: ((0.0, 325.0), (0.14, 690.0), (0.21, 700.0), (0.29, 585.0), (0.41, 455.0),
          (0.51, 420.0)),
    1.5: ((0.0, 75.0), (0.02, 185.0), (0.06, 215.0), (0.11, 175.0), (0.21, 350.0),
          (0.29, 190.0), (0.39, -80.0), (0.49, -175.0)),
}  # fmt: skip
#: The specimens of the staircases, by diameter: the first and the last of the series ``B1``
STAIRCASES = {5.0: (31, 40), 2.5: (26, 35), 1.5: (30, 37)}


# -- the data ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Test:
    """A test of the dataset: its ``specimen``, whose name gives its ``diameter`` (mm) and
    ``series``, the largest ``stress`` of its cycle (MPa; its amplitude, as ``R = -1``), its
    ``cycles``, whether it was stopped unbroken (``runout``) and its ``frequency`` (kHz)."""

    specimen: str
    diameter: float
    series: str
    number: int
    stress: float
    cycles: float
    runout: bool
    frequency: float = math.nan


def fetch(directory, *, calculators: bool = True, timeout: float = 300.0) -> Path:
    """The workbook of all the tests, and those of the authors' fits with ``calculators``, in
    ``directory``, downloaded from Materials Commons where they are missing (2 MB in all): its
    path."""
    paths = [TESTS_FILE, *(CALCULATOR_FILES.values() if calculators else ())]
    files = {f.path: f for f in materials_commons.folder(DATASET, "/Fatigue Testing/Data",
                                                         timeout=timeout)}  # fmt: skip
    for path in paths:
        if path not in files:
            raise FileNotFoundError(f"{path}: no such file in dataset {DATASET}")
        materials_commons.fetch(DATASET, files[path], directory, timeout=timeout)
    return Path(directory)


def _located(path, name: str) -> Path:
    path = Path(path)
    if path.is_dir():
        found = [path / name.rsplit("/", 1)[1], path / name.lstrip("/")]
        path = next((p for p in found if p.is_file()), found[0])
    if not path.is_file():
        raise FileNotFoundError(f"{path}: fetch the workbooks first (fetch)")
    return path


def tests(path) -> list[Test]:
    """The tests of the workbook of all the tests (``path``, the folder that :func:`fetch`
    filled, or a copy of the dataset), in its order; but the records without a cycle or a
    frequency, which are no tests."""
    path = _located(path, TESTS_FILE)
    sheets = read_xlsx(path)
    if "Compiled Data" not in sheets:
        raise KeyError(f"{path.name}: no sheet 'Compiled Data'")
    rows = sheets["Compiled Data"]
    head = next((k for k, row in enumerate(rows[:5]) if "specimen" in _heads(row)), None)
    if head is None:
        raise KeyError(f"{path.name}: the sheet 'Compiled Data' has no column 'specimen'")
    heads = _heads(rows[head])
    at = [_column(heads, start, "Compiled Data")
          for start in ("specimen", "stress", "cycles", "run-out", "frequency")]  # fmt: skip
    out = []
    for row in rows[head + 1 :]:
        row = list(row) + [None] * (len(heads) - len(row))
        name, stress, cycles, runout, frequency = (row[c] for c in at)
        if not isinstance(name, str) or name.count("-") != 3:
            continue
        _, diameter, series, number = name.split("-")
        stress, cycles, frequency = _number(stress), _number(cycles), _number(frequency)
        if not (stress > 0 and cycles > 1 and frequency > 0):
            continue
        out.append(Test(name, float(diameter), series, int(number), stress, cycles,
                        str(runout).strip().lower() == "yes", frequency))  # fmt: skip
    return out


def series(tests, diameter: float, *, as_built: bool = True) -> list[Test]:
    """The tests of a ``diameter`` that the paper analyses as built, or with ``as_built`` false
    those of the series ``1VC1`` and ``2VC1``, which it does not describe."""
    return [t for t in tests if t.diameter == diameter and ("VC" in t.series) != as_built]


def staircase_tests(tests, diameter: float) -> list[Test]:
    """The tests of the staircase of a ``diameter`` as built, in the order of their numbers."""
    first, last = STAIRCASES[diameter]
    found = [t for t in tests if t.diameter == diameter and t.series == "B1"
             and first <= t.number <= last]  # fmt: skip
    return sorted(found, key=lambda t: t.number)


def staircase_levels(stress) -> tuple[float, float]:
    """The mean and the standard deviation of the stresses of a staircase: what the paper prints
    as the strength by the staircase."""
    s = np.asarray(stress, dtype=float)
    return float(s.mean()), float(s.std())


def fit(tests, **options) -> RandomLimitFit:
    """The random fatigue-limit model of ``tests`` (:class:`Test`, or triples of a stress, a
    life and a flag of run-out, as :data:`FIGURE_TESTS`), with the ``options`` of
    :func:`~morphogen.homogenization.random_fatigue_limit.fit_random_limit`."""
    rows = [(t.stress, t.cycles, t.runout) if isinstance(t, Test) else t for t in tests]
    stress, cycles, runout = zip(*rows, strict=True)
    return fit_random_limit(stress, cycles, runout, **options)


# -- the calculator of the authors ----------------------------------------------------------------


@dataclass(frozen=True)
class Calculator:
    """A fit that the authors saved: ``ln 2N = intercept + slope ln(S - γ) + e``, ``e`` normal
    of deviation ``scatter``, ``γ`` a Weibull law of scale ``limit`` and ``modulus``; with the
    logarithm of the likelihood that the workbook shows (``shown``) and the ``mean`` and the
    ``deviation`` of the strength at 10⁸ cycles.

    The workbook takes as the quantile ``p`` of ``ln 2N`` the sum of the quantiles ``p`` of
    ``slope ln(S - γ)`` and of ``e``: the methods here do the same."""

    intercept: float
    slope: float
    scatter: float
    limit: float
    modulus: float
    shown: float = math.nan
    mean: float = math.nan
    deviation: float = math.nan

    def _lives(self, u, stress: float):
        """``ln N`` at the probability ``1 - exp(-exp(u))`` of a shorter life."""
        z = -special.ndtri_exp(-np.exp(u))
        limit = self.limit * np.exp(np.asarray(u) / self.modulus)
        with np.errstate(divide="ignore"):
            return (self.intercept - math.log(2.0) + self.slope * np.log(stress - limit)
                    + self.scatter * z)  # fmt: skip

    def log_likelihood(self, tests) -> float:
        """The logarithm of the likelihood of the ``tests`` (densities of ``ln N``)."""
        total = 0.0
        for test in tests:
            w, stress = math.log(test.cycles), test.stress
            high = min(self.modulus * math.log(stress / self.limit), 3.5)

            def excess(u: float, w: float = w, stress: float = stress) -> float:
                return float(self._lives(u, stress)) - w

            u = optimize.brentq(excess, -36.0, high - 1e-12, xtol=1e-12)
            total -= math.exp(u)
            if not test.runout:
                step = 1e-6
                density = (excess(u + step) - excess(u - step)) / (2.0 * step)
                total += u - math.log(density)
        return total

    def strength_moments(self, cycles: float = CYCLES) -> tuple[float, float]:
        """The mean and the standard deviation of the strength at ``cycles`` (MPa)."""
        u = np.linspace(-37.0, 3.6, 40001)
        z = -special.ndtri_exp(-np.exp(u))
        weight = np.exp(u - np.exp(u))
        x = self.limit * np.exp(u / self.modulus) + np.exp(
            (math.log(2.0 * cycles) - self.intercept - self.scatter * z) / self.slope
        )
        mass = integrate.trapezoid(weight, u)
        mean = integrate.trapezoid(weight * x, u) / mass
        return float(mean), float(
            math.sqrt(integrate.trapezoid(weight * (x - mean) ** 2, u) / mass)
        )


def calculator(path, diameter: float | None = None) -> Calculator:
    """The fit saved in a workbook of the authors' calculator: its ``path``, or a folder and the
    ``diameter`` of the group."""
    if diameter is not None:
        path = _located(path, CALCULATOR_FILES[diameter])
    sheet = read_xlsx(path).get("RFL")
    if sheet is None:
        raise KeyError(f"{Path(path).name}: no sheet 'RFL'")

    def beside(label: str) -> float:
        for row in sheet[:45]:
            for column, value in enumerate(row):
                if isinstance(value, str) and value.strip() == label:
                    return _number(next((v for v in row[column + 1 :] if v is not None), None))
        raise KeyError(f"{Path(path).name}: no {label!r} in the sheet 'RFL'")

    law = next((row[7] for row in sheet[:6] if len(row) > 7 and row[7]), None)
    if law != "Weibull":
        raise ValueError(f"{Path(path).name}: a Weibull law of the fatigue limit, not {law!r}")
    shown = math.nan
    for above, row in itertools.pairwise(sheet[:11]):
        if "LLIKE_N" in above:
            shown = _number(row[above.index("LLIKE_N")])
    return Calculator(beside("B0"), beside("slope B1"), beside("err-stdev"), beside("Eta"),
                      beside("Beta"), shown, beside("Mean"),
                      beside("Standard Deviation"))  # fmt: skip


# -- the size of the specimens ---------------------------------------------------------------------


def stressed_sizes(diameter: float, modulus: float | None = None, *, density: float = 7.9e-9,
                   frequency: float = 19.5e3) -> tuple[float, float]:  # fmt: skip
    """The stressed area (mm²) and volume (mm³) of a specimen: those of its straight gauge, or
    with a Weibull ``modulus`` the area and the volume that at the largest stress would fail as
    often, ``∫ (σ / σmax)^modulus dA`` over the gauge and its fillets. The stress is then that of
    the standing wave along the axis, ``(A σ)' = -ρ ω² A u``, ``σ = E u'``, from its node at the
    middle, at the ``frequency`` (Hz) for the ``density`` (t/mm³; that of the alloy is not in the
    paper, 7.9 g/cm³ is assumed)."""
    length, fillet = GAUGES[diameter]
    radius = 0.5 * diameter
    if modulus is None:
        return math.pi * diameter * length, math.pi * radius**2 * length
    half = 0.5 * length
    end = half + math.sqrt(fillet**2 - (fillet - (FLANGE - radius)) ** 2)

    def section(z):
        beyond = np.maximum(np.asarray(z) - half, 0.0)
        return radius + fillet - np.sqrt(fillet**2 - beyond**2)

    inertia = density * (2.0 * math.pi * frequency) ** 2

    def wave(z, state):
        area = section(z) ** 2
        return [state[1] / (area * YOUNG), -inertia * area * state[0]]

    z = np.unique(np.concatenate([np.linspace(0, half, 200), np.linspace(half, end, 800)]))
    found = integrate.solve_ivp(wave, (0.0, end), [0.0, radius**2], t_eval=z, rtol=1e-9,
                                atol=1e-12, max_step=0.25)  # fmt: skip
    r = section(z)
    share = np.maximum(found.y[1] / r**2, 0.0) ** modulus
    slant = np.sqrt(1.0 + np.gradient(r, z) ** 2)
    return (float(2.0 * integrate.trapezoid(share * 2.0 * math.pi * r * slant, z)),
            float(2.0 * integrate.trapezoid(share * math.pi * r**2, z)))  # fmt: skip


# -- the mean stress -------------------------------------------------------------------------------


def _goodman(amplitude, mean):
    return amplitude / (1.0 - mean / TENSILE)


def _goodman_back(reversed_, mean):
    return reversed_ * (1.0 - mean / TENSILE)


def _gerber(amplitude, mean):
    return amplitude / (1.0 - (mean / TENSILE) ** 2)


def _gerber_back(reversed_, mean):
    return reversed_ * (1.0 - (mean / TENSILE) ** 2)


def _swt(amplitude, mean):
    return np.sqrt((amplitude + mean) * amplitude)


def _swt_back(reversed_, mean):
    return 0.5 * (np.sqrt(np.square(mean) + 4.0 * np.square(reversed_)) - mean)


#: The formulas of the mean stress without a parameter to fit: the strength (an amplitude) at a
#: mean stress into that at none, and back. Goodman ``σa / (1 - σm / Rm)``, Gerber
#: ``σa / (1 - (σm / Rm)²)``, Smith, Watson and Topper ``sqrt((σa + σm) σa)``
MEAN_STRESS_LAWS = {
    "Goodman": (_goodman, _goodman_back),
    "Gerber": (_gerber, _gerber_back),
    "Smith-Watson-Topper": (_swt, _swt_back),
}


def corrected(amplitude, mean, to, law: str):
    """The strength at the mean stress ``to`` from the strength ``amplitude`` at the ``mean``
    stress (MPa), by a ``law`` of :data:`MEAN_STRESS_LAWS`."""
    if law not in MEAN_STRESS_LAWS:
        raise ValueError(f"corrected: a law among {tuple(MEAN_STRESS_LAWS)}, not {law!r}")
    forth, back = MEAN_STRESS_LAWS[law]
    return back(forth(amplitude, mean), to)


def haigh(first, second, to):
    """The strength at the mean stress ``to`` on the line through two groups, each a pair of its
    strength and its mean stress (MPa)."""
    slope = (second[0] - first[0]) / (second[1] - first[1])
    return first[0] + slope * (to - first[1])


# -- the explanations ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimate:
    """A ``value`` with its interval at 95 %, ``low`` to ``high``."""

    value: float
    low: float
    high: float

    def draws(self, count: int, rng) -> np.ndarray:
        """Draws of a normal law split at the value, of the two half-widths of the interval."""
        z = rng.standard_normal(count) / 1.959963984540054
        return self.value + np.where(z > 0, z * (self.high - self.value),
                                     z * (self.value - self.low))  # fmt: skip


@dataclass(frozen=True)
class Prediction:
    """The strength at 10⁸ cycles of the group ``target`` that an ``explanation`` predicts from
    the groups ``source`` (``predicted``, median over the specimens, MPa), and the ``measured``
    one."""

    explanation: str
    source: str
    target: str
    predicted: Estimate
    measured: Estimate

    @property
    def difference(self) -> Estimate:
        """The measured strength less the predicted one, its interval from theirs (Zou & Donner
        2008): the explanation is excluded at 95 % where 0 is out of it."""
        p, m = self.predicted, self.measured
        gap = m.value - p.value
        return Estimate(gap, gap - math.hypot(m.value - m.low, p.high - p.value),
                        gap + math.hypot(m.high - m.value, p.value - p.low))  # fmt: skip

    @property
    def excluded(self) -> bool:
        """Whether the interval of the difference leaves 0 out."""
        return not self.difference.low <= 0.0 <= self.difference.high


def strength(fit: RandomLimitFit, *, size: float = 1.0, cycles: float = CYCLES) -> Estimate:
    """The median strength of a group at ``cycles`` and its interval, by its ``fit``; for
    specimens ``size`` times larger, by the weakest link."""
    return Estimate(fit.strength(cycles, size=size), *fit.strength_interval(cycles, size=size))


def weakest_link(fits, source: str, target: str, *, by: str = "area",
                 gauge: bool = True) -> Estimate:  # fmt: skip
    """The strength of the group ``target`` from the fit of ``source`` alone (``fits``, by the
    names of :data:`GROUPS`): the median of the weakest of the links that the ratio of their
    stressed areas (``by="volume"``: volumes) makes. ``gauge`` false counts the fillets and the
    standing wave (:func:`stressed_sizes`)."""
    if by not in ("area", "volume"):
        raise ValueError(f"weakest_link: by 'area' or 'volume', not {by!r}")
    model = fits[source].model
    modulus = None if gauge else model.modulus
    sizes = [stressed_sizes(GROUPS[name].diameter, modulus)[by == "volume"]
             for name in (source, target)]  # fmt: skip
    return strength(fits[source], size=sizes[1] / sizes[0])


@dataclass(frozen=True)
class Explanations:
    """What :func:`explain` finds: the ``measured`` strengths by group, the ``predictions``, the
    slope of the line of Haigh (``slope``: the strength lost per MPa of residual stress), and the
    residual stress at the surface of the 2.5 mm that each law of the mean stress would need to
    give its strength (``needed``, MPa), which the paper did not measure."""

    measured: dict[str, Estimate]
    predictions: tuple[Prediction, ...]
    slope: Estimate
    needed: dict[str, Estimate] = field(default_factory=dict)

    def find(self, explanation: str, target: str, source: str | None = None) -> Prediction:
        """The prediction of ``target`` by an ``explanation`` (from ``source`` if given)."""
        for p in self.predictions:
            if (p.explanation, p.target) == (explanation, target) and source in (None, p.source):
                return p
        raise KeyError(f"no prediction of {target!r} by {explanation!r}")


def explain(fits, *, draws: int = 20000, seed: int = 0) -> Explanations:
    """The strengths at 10⁸ cycles that each explanation predicts (see the module), from the
    ``fits`` of the groups ``"5.0"``, ``"2.5"``, ``"1.5"`` and ``"relieved"``
    (:func:`fit`); the intervals of the laws of the mean stress by ``draws`` of the strengths and
    of the residual stresses (normal, of the ± of the paper) from ``seed``. The profiles of the
    likelihood take one to two minutes."""
    names = ("5.0", "2.5", "1.5", "relieved")
    measured = {name: strength(fits[name]) for name in names}
    out, weakest = [], {}
    for by in ("area", "volume"):
        for source in names[:3]:
            for target in names[:3]:
                if source != target:
                    weakest[by, source, target] = value = weakest_link(fits, source, target, by=by)
                    out.append(Prediction(f"weakest link, {by}", source, target, value,
                                          measured[target]))  # fmt: skip
    rng = np.random.default_rng(seed)
    drawn = {name: measured[name].draws(draws, rng) for name in names}
    residual = {name: GROUPS[name].residual[0] for name in ("5.0", "relieved", "1.5")}
    left = {name: residual[name] + GROUPS[name].residual[1] * rng.standard_normal(draws)
            for name in residual}  # fmt: skip

    def estimate(function, *arguments) -> Estimate:
        """``function`` at the estimates and over the draws of its arguments."""
        with np.errstate(divide="ignore", invalid="ignore"):
            value = float(function(*(np.float64(a[0]) for a in arguments)))
            low, high = np.nanquantile(function(*(a[1] for a in arguments)), [0.025, 0.975])
        return Estimate(value, float(low), float(high))

    s = {name: (measured[name].value, drawn[name]) for name in names}
    m = {name: (residual[name], left[name]) for name in residual}
    needed = {}
    for law, (forth, _) in MEAN_STRESS_LAWS.items():
        for target in ("relieved", "1.5"):
            value = estimate(lambda a, b, c, law=law: corrected(a, b, c, law),
                             s["5.0"], m["5.0"], m[target])  # fmt: skip
            out.append(Prediction(law, "5.0", target, value, measured[target]))

        def need(a, b, c, forth=forth, law=law):
            """The mean stress at which the strength ``a`` at ``b`` becomes ``c``."""
            full = forth(a, b)
            if law == "Smith-Watson-Topper":
                return full**2 / c - c
            lost = np.clip(1.0 - c / full, 0.0, None)
            return TENSILE * (lost if law == "Goodman" else np.sqrt(lost))

        needed[law] = estimate(need, s["5.0"], m["5.0"], s["2.5"])

    def line(a, b, c, d, to):
        return haigh((a, b), (c, d), to)

    pair = (s["5.0"], m["5.0"], s["relieved"], m["relieved"])
    laws = {"Haigh's line": (line, "5.0, relieved", pair)}
    for law in MEAN_STRESS_LAWS:
        laws[law] = (lambda a, b, to, law=law: corrected(a, b, to, law), "5.0", pair[:2])
    out.append(Prediction("Haigh's line", "5.0, relieved", "1.5",
                          estimate(line, *pair, m["1.5"]), measured["1.5"]))  # fmt: skip
    # both: at the same residual stress, the gain of the weakest link to the uncertain 1/modulus
    gain = weakest["area", "5.0", "1.5"].value / measured["5.0"].value
    spread = fits["5.0"].model.spread
    share = Estimate(spread, *fits["5.0"].spread_interval()).draws(draws, rng) / spread
    power = (1.0, np.maximum(share, 0.0))
    for law, (function, source, arguments) in laws.items():
        value = estimate(lambda *a, function=function: function(*a[:-1]) * gain ** a[-1],
                         *arguments, m["1.5"], power)  # fmt: skip
        out.append(Prediction(f"{law} and weakest link", source, "1.5", value, measured["1.5"]))
    slope = estimate(lambda a, b, c, d: (c - a) / (b - d), *pair)
    needed["Haigh's line"] = estimate(
        lambda a, b, c, d, e: b - (e - a) * (b - d) / (c - a), *pair, s["2.5"]
    )
    return Explanations(measured, tuple(out), slope, needed)


def pooled(tests, *, by: str | None = "area", **options) -> RandomLimitFit:
    """One random fatigue-limit model of the three diameters as built together, that of the
    5.0 mm (size 1), the others weaker or stronger by the weakest link in the ratio of their
    stressed areas (``by="volume"``: volumes; None: no effect of the size). Its likelihood
    against that of the three fits apart tests whether the size is the whole difference."""
    if by not in ("area", "volume", None):
        raise ValueError(f"pooled: by 'area', 'volume' or None, not {by!r}")
    rows = [t for d in GAUGES for t in series(tests, d)]
    reference = stressed_sizes(5.0)
    if by is None:
        return fit(rows, **options)
    size = [stressed_sizes(t.diameter)[by == "volume"] / reference[by == "volume"] for t in rows]
    return fit(rows, size=size, **options)


def murakami_ratio(first: float, second: float) -> float:
    """The strength of specimens whose cracks start from defects of the area ``second`` over that
    from ``first`` (µm²), at the same hardness, place and load: Murakami's ``area^(-1/12)``, the
    power -1/6 of the square root of the area."""
    return (second / first) ** (-1.0 / 12.0)


__all__ = [
    "ABSTRACT_1_5",
    "CALCULATOR_FILES",
    "CYCLES",
    "DATASET",
    "DOI",
    "FIGURE_TESTS",
    "FLANGE",
    "GAUGES",
    "GROUPS",
    "LICENCE",
    "MEAN_STRESS_LAWS",
    "PAPER_DOI",
    "RESIDUAL_PROFILES",
    "SOURCES",
    "STAIRCASES",
    "TENSILE",
    "TESTS_FILE",
    "YIELD",
    "YOUNG",
    "Calculator",
    "Estimate",
    "Explanations",
    "Group",
    "Prediction",
    "Test",
    "calculator",
    "corrected",
    "explain",
    "fetch",
    "fit",
    "haigh",
    "murakami_ratio",
    "pooled",
    "series",
    "staircase_levels",
    "staircase_tests",
    "strength",
    "stressed_sizes",
    "tests",
    "weakest_link",
]
