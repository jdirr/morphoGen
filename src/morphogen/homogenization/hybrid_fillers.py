"""Two fillers in one matrix: does the hybrid do better than each of them alone?

Carbon black between graphene platelets, particles between fibres: a hybrid is said to have a
*synergy* when the two fillers together do more than either would. The comparison is often made
with the first filler alone at its own content, to which the second was added: the hybrid then
holds more filler, and would conduct better anyway. This module asks the two questions that the
word covers, on measured values or on computed ones:

* **At the same total content**, does the hybrid beat each filler alone? Both, since a better
  filler taken alone is no synergy. The values are compared by their logarithms (conductivities
  spread over decades), each with the error of its repeats (Welch).
* **Against the additive rule**: the hybrid of contents ``a`` and ``b`` does as well as ``A`` of
  the first filler alone, or ``B`` of the second. Each unit of a filler standing for a fixed
  amount of the other, ``a / A + b / B = 1``; the sum, the *interaction index*, is below 1 when
  the fillers help each other and above 1 when they hinder each other (Berenbaum 1989, for
  drugs; the thresholds of mixed fillers written ``φ_a / φ_ca + φ_b / φ_cb = 1`` are the same
  rule at the threshold).

The first is the stronger claim: a hybrid that beats both fillers alone has an index below 1,
since ``A`` and ``B`` are then both above ``a + b``; a hybrid can be better than additive and yet
worse than the better of its fillers.

* :func:`synergy`: the two questions on the values of a set of compositions ``(a, b)``;
  :func:`read_compositions` reads them from a CSV file.
* :func:`hybrid_study`: the conduction of computed hybrids and of each filler alone, through the
  contacts and the tunnelling gaps between their particles
  (:mod:`morphogen.homogenization.particle_networks`), and the same test on it.

Theory notes §492."""

from __future__ import annotations

import csv
import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.domain import Domain
from morphogen.homogenization.particle_networks import network_study
from morphogen.homogenization.repeats import Estimate, Repeats, Sample, interval

__all__ = [
    "VERDICTS",
    "Estimate",
    "HybridStudy",
    "Repeats",
    "SynergyTest",
    "hybrid_of",
    "hybrid_study",
    "parse_compositions",
    "read_compositions",
    "synergy",
]

#: The answers of the test of a hybrid
VERDICTS = {
    "synergy": "better than each filler alone at the same total content",
    "better than additive": "better than the additive rule, not shown to beat both fillers alone",
    "worse than additive": "worse than the additive rule: the fillers hinder each other",
    "undetermined": "no difference shown from the additive rule at this scatter",
    "untestable": "a filler alone is missing at this total content: nothing to compare with",
}
#: The draws of the values of the samples for the interval of the interaction index
_DRAWS = 20_000


def _sample(values, sign: float, logs: bool) -> Sample:
    """The mean of the decimal logarithms of the values (of their opposites for a ``sign`` -1)."""
    if isinstance(values, Repeats):
        if logs:
            raise ValueError("log10: lists of logarithms, not means and deviations")
        if not values.mean > 0:
            raise ValueError("synergy: positive values (they are compared by their logarithms)")
        # a log-normal law of this mean and deviation
        spread = math.log1p((values.std / values.mean) ** 2)
        mean = (math.log(values.mean) - 0.5 * spread) / math.log(10.0)
        return Sample.of(Repeats(sign * mean, math.sqrt(spread) / math.log(10.0), values.n))
    x = np.atleast_1d(np.asarray(values, dtype=float))
    if not logs:
        if not np.all(x > 0):
            raise ValueError("synergy: positive values (they are compared by their logarithms)")
        x = np.log10(x)
    return Sample.of(sign * x)


class _Alone:
    """A filler alone: the samples at its contents, in increasing order."""

    def __init__(self, samples: dict[float, Sample]) -> None:
        self.contents = np.array(sorted(samples))
        self.samples = [samples[c] for c in sorted(samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def at(self, content: float):
        """The terms ``(weight, sample)`` of the value at a content, straight in logarithms
        between the two that hold it; None outside them."""
        c = self.contents
        exact = np.flatnonzero(np.isclose(c, content, rtol=1e-9))
        if exact.size:
            return [(1.0, self.samples[exact[0]])]
        if not (len(c) and c[0] < content < c[-1]):
            return None
        k = int(np.searchsorted(c, content)) - 1
        t = math.log(content / c[k]) / math.log(c[k + 1] / c[k])
        return [(1.0 - t, self.samples[k]), (t, self.samples[k + 1])]

    def loads(self, content: float, values: np.ndarray, target: np.ndarray):
        """The least and the largest of ``content / C``, ``C`` the first content at which the
        filler alone reaches the ``target`` (both per draw of its ``values``): one value, or a
        bound where the contents tested stop short."""
        c = self.contents
        low = np.zeros(len(target))
        high = np.full(len(target), content / c[-1])  # not reached: more than the last one
        todo = np.ones(len(target), dtype=bool)
        first = values[:, 0] >= target  # from the first content on, less of it perhaps
        low[first], high[first] = content / c[0], np.inf
        equal = values[:, 0] == target
        high[equal] = content / c[0]
        todo &= ~first
        for k in range(len(c) - 1):
            here = todo & (values[:, k + 1] >= target)
            rise = values[here, k + 1] - values[here, k]
            t = (target[here] - values[here, k]) / rise
            reached = c[k] * (c[k + 1] / c[k]) ** t
            low[here] = high[here] = content / reached
            todo &= ~here
        return low, high


@dataclass(frozen=True)
class SynergyTest:
    """The test of a hybrid (:func:`synergy`): its ``contents`` of the two fillers (``names``),
    the ``gains`` over each filler alone at the same total content (decimal logarithms of the
    ratios; None where this filler alone is not known there), the interaction ``index`` against
    the additive rule (None without both fillers alone), all with their intervals at the
    ``level`` of confidence, the ``verdict`` (:data:`VERDICTS`) and ``notes``. ``bound``: "at
    most" or "at least" where the fillers alone were not tested up, or down, to the value of the
    hybrid, which only bounds the index."""

    contents: tuple[float, float]
    names: tuple[str, str]
    gains: tuple[Estimate | None, Estimate | None]
    index: Estimate | None
    verdict: str
    level: float
    notes: tuple[str, ...] = ()
    bound: str = ""

    @property
    def total(self) -> float:
        return float(sum(self.contents))

    def to_dict(self) -> dict:
        out = {"contents": dict(zip(self.names, self.contents, strict=True)), "total": self.total,
               "verdict": self.verdict, "level": self.level}  # fmt: skip
        for name, gain in zip(self.names, self.gains, strict=True):
            out[f"gain over {name} (log10)"] = None if gain is None else gain.to_dict()
        out["interaction index"] = None if self.index is None else self.index.to_dict()
        out["bound"] = self.bound
        out["notes"] = list(self.notes)
        return out

    def text(self) -> str:
        """The result in words."""
        a, b = self.names
        percent = f"{100 * self.level:g} %"
        lines = [f"{a} {self.contents[0]:g} + {b} {self.contents[1]:g}: {self.verdict} "
                 f"({VERDICTS[self.verdict]})"]  # fmt: skip
        for name, gain in zip(self.names, self.gains, strict=True):
            if gain is None:
                lines.append(f"  over {name} alone at {self.total:g}: not known")
                continue
            line = f"  over {name} alone at {self.total:g}: x {10.0**gain.value:.3g}"
            if math.isfinite(gain.low):
                line += f" ({percent}: {10.0**gain.low:.3g} to {10.0**gain.high:.3g})"
            else:
                line += " (no repeats: no interval)"
            lines.append(line)
        if self.index is not None:
            line = "  interaction index " + f"{self.bound} {self.index.value:.3g}".strip()
            lines.append(line + f" ({percent}: {self.index.low:.3g} to {self.index.high:.3g})")
        return "\n".join(lines + [f"  {note}" for note in self.notes])


def _groups(data, better: str, log10: bool):
    """The samples of a set of compositions: the hybrids and each filler alone."""
    if better not in ("higher", "lower"):
        raise ValueError(f"better: higher or lower, got {better!r}")
    sign = 1.0 if better == "higher" else -1.0
    hybrids: dict[tuple[float, float], Sample] = {}
    alone: tuple[dict, dict] = ({}, {})
    for key, values in data.items():
        a, b = (float(v) for v in key)
        if not (a >= 0 and b >= 0 and math.isfinite(a + b)):
            raise ValueError(f"synergy: contents of zero or more, got {key!r}")
        sample = _sample(values, sign, log10)
        if a > 0 and b > 0:
            hybrids[a, b] = sample
        elif a > 0:
            alone[0][a] = sample
        elif b > 0:
            alone[1][b] = sample  # (0, 0), the matrix, has no part in the test
    return hybrids, (_Alone(alone[0]), _Alone(alone[1]))


def _index(contents, hybrid: Sample, alone, level: float, rng) -> tuple[Estimate, str]:
    """The interaction index, with its interval from draws of every mean (Student's law), and
    which bound it is, if any: a filler alone not tested up (or down) to the hybrid."""
    samples = [hybrid, *alone[0].samples, *alone[1].samples]
    means = np.array([s.mean for s in samples])
    errors = np.array([s.error for s in samples])
    draws = means[None, :]
    if np.all(np.isfinite(errors)):
        noise = np.column_stack([rng.standard_t(max(s.dof, 1.0), _DRAWS) for s in samples])
        draws = np.vstack([draws, means + errors * noise])
    low, high = np.zeros(len(draws)), np.zeros(len(draws))
    at = 1
    for content, filler in zip(contents, alone, strict=True):
        lo, hi = filler.loads(content, draws[:, at : at + len(filler)], draws[:, 0])
        low, high = low + lo, high + hi
        at += len(filler)
    bound = "" if low[0] == high[0] else "at most" if math.isfinite(high[0]) else "at least"
    value = float(high[0] if math.isfinite(high[0]) else low[0])
    if len(draws) == 1:
        return Estimate(value, 0.0, math.inf), bound
    q = 0.5 * (1.0 - level)
    lower = float(np.quantile(low[1:], q))
    upper = float(np.quantile(high[1:], 1.0 - q, method="higher"))
    return Estimate(value, lower, upper), bound


def synergy(data: Mapping, *, better: str = "higher", level: float = 0.95,
            names: Sequence[str] = ("first", "second"), log10: bool = False,
            seed: int = 0) -> list[SynergyTest]:  # fmt: skip
    """The test of every hybrid of a set of compositions, in the order given (see
    :mod:`morphogen.homogenization.hybrid_fillers`).

    ``data``: the values of each composition ``(a, b)``, the contents of the two fillers in any
    one unit (volume, or weight, fractions): a list of repeats, or :class:`Repeats`. The
    compositions ``(a, 0)`` and ``(0, b)`` are the fillers alone: each at the total content of
    the hybrid, or on both sides of it (straight lines between the logarithms).

    ``better``: whether a good material has a ``higher`` value (conductivity, modulus) or a
    ``lower`` one (resistance). ``log10``: the values are decimal logarithms already.

    A hybrid has a synergy when it beats both fillers alone, each interval of the gain above
    zero: two one-sided claims that must both hold, which needs no correction for their number.
    The interval of the interaction index comes from draws of all the means within their errors
    (``seed``). Without repeats nothing is shown: the gains come without an interval."""
    if not 0 < level < 1:
        raise ValueError("level: between 0 and 1")
    first, second = (str(n) for n in names)
    hybrids, alone = _groups(data, better, log10)
    if not hybrids:
        raise ValueError("synergy: no composition with both fillers")
    out = []
    for contents, sample in hybrids.items():
        total = sum(contents)
        gains: list[Estimate | None] = []
        notes = []
        for name, filler in zip((first, second), alone, strict=True):
            terms = filler.at(total)
            if terms is None:
                gains.append(None)
                notes.append(f"{name} alone: no value at {total:g}, nor on both sides of it")
                continue
            if len(terms) > 1:
                notes.append(f"{name} alone at {total:g}: between two contents")
            gains.append(interval([(1.0, sample), *((-w, s) for w, s in terms)], level))
        index, bound = None, ""
        if len(alone[0]) and len(alone[1]):
            index, bound = _index(contents, sample, alone, level, np.random.default_rng(seed))
            if bound:
                way = "up" if bound == "at most" else "down"
                notes.append(f"interaction index: a bound, a filler alone not being tested {way} "
                             "to the value of the hybrid")  # fmt: skip
        known = [g for g in gains if g is not None]
        if len(known) == 2 and all(g.low > 0 for g in known):
            verdict = "synergy"
            if index is not None:  # (beating both fillers alone, it is below 1)
                index = Estimate(index.value, index.low, min(index.high, 1.0))
        elif index is not None and index.high < 1:
            verdict = "better than additive"
        elif index is not None and index.low > 1:
            verdict = "worse than additive"
        elif len(known) < 2:
            verdict = "untestable"
        else:
            verdict = "undetermined"
        out.append(SynergyTest(contents, (first, second), (gains[0], gains[1]), index, verdict,
                               level, tuple(notes), bound))  # fmt: skip
    return out


def read_compositions(path: str | Path) -> tuple[dict, tuple[str, str]]:
    """The compositions of a CSV file and the names of the two fillers: its first two columns
    hold their contents, the third the values, one row per repeat; or the columns ``mean``,
    ``std`` and ``n`` of the repeats."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        return parse_compositions(file.read())


def parse_compositions(text: str) -> tuple[dict, tuple[str, str]]:
    """The compositions of the text of a file (:func:`read_compositions`)."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) < 2:
        raise ValueError("compositions: a line of names, then one line per value")
    separator = next((c for c in (";", "\t") if c in lines[0]), ",")
    rows = [[v.strip() for v in row] for row in csv.reader(lines, delimiter=separator)]
    head = rows[0]
    if len(head) < 3:
        raise ValueError("compositions: three columns or more: two contents and the value")

    def number(value: str) -> float:
        return float(value.replace(",", ".")) if separator != "," else float(value)

    low = [name.lower() for name in head]
    given = all(name in low[2:] for name in ("mean", "std", "n"))
    data: dict = {}
    for k, row in enumerate(rows[1:], start=2):
        try:
            key = (number(row[0]), number(row[1]))
            if given:
                mean, std, n = (number(row[low.index(name)]) for name in ("mean", "std", "n"))
                if key in data:
                    raise ValueError("a composition given twice")
                data[key] = Repeats(mean, std, int(n))
            else:
                data.setdefault(key, []).append(number(row[2]))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"compositions: line {k}: {exc}") from None
    return data, (head[0], head[1])


# -- computed hybrids ---------------------------------------------------------------------------


@dataclass
class HybridStudy:
    """Computed hybrids (:func:`hybrid_study`): for each composition ``(a, b)``, the decimal
    logarithms of the conductivity of its realizations (``log10``, the means over the three
    axes) and their mean ``critical_gaps``; and the ``tests`` of the hybrids."""

    names: tuple[str, str]
    length: float
    log10: dict[tuple[float, float], np.ndarray]
    critical_gaps: dict[tuple[float, float], np.ndarray]
    tests: list[SynergyTest] = field(default_factory=list)

    def rows(self) -> list[dict]:
        """A row per composition: the contents, the critical gap and the logarithm of the
        conductivity, with their standard errors."""
        out = []
        for key, logs in self.log10.items():
            gaps, n = self.critical_gaps[key], len(logs)
            row = {self.names[0]: key[0], self.names[1]: key[1], "realizations": n}
            for name, x in (("critical_gap", gaps), ("log10_conductivity", logs)):
                row[name] = float(np.mean(x))
                row[f"{name}_error"] = (
                    float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else math.nan
                )
            out.append(row)
        return out


def hybrid_of(model) -> tuple[list[dict], tuple[float, float], dict]:
    """The two fillers of a :class:`~morphogen.models.granular.Granular` whose mixture holds two
    shapes of given ``volume_share``, their volume fractions and the other parameters of the
    model: what :func:`hybrid_study` takes."""
    from morphogen.models.granular import Granular

    mixture = [dict(cfg) for cfg in model.mixture] if isinstance(model, Granular) else []
    shares = [cfg.pop("volume_share", None) for cfg in mixture]
    if len(mixture) != 2 or None in shares or model.number is not None or min(shares) <= 0:
        raise ValueError(
            "a hybrid: a model granular with a volume_fraction and a mixture of two shapes, each "
            "with its volume_share"
        )
    part = model.fraction() / sum(shares)
    kept = {f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
    for name in ("mixture", "volume_fraction", "number"):
        del kept[name]
    return mixture, (part * shares[0], part * shares[1]), kept


def hybrid_study(fillers: Sequence[Mapping], domain: Domain, hybrids, *, length: float,
                 alone=None, realizations: int = 5, seed: int = 0, conductance=1.0,
                 names: Sequence[str] | None = None, level: float = 0.95,
                 progress=None, **options) -> HybridStudy:  # fmt: skip
    """The conduction of hybrids through the contacts and the tunnelling gaps of their
    particles, each filler alone beside them, and their :func:`synergy`.

    ``fillers``: the two kinds of particles, as the entries of a ``mixture`` of
    :class:`~morphogen.models.granular.Granular` (``{"shape": "plate", "aspect_ratio": 0.05,
    "diameter": 1.0}``...; the diameters are those of the spheres of the same volume).
    ``hybrids``: the volume fractions ``(a, b)``. ``alone``: the volume fractions at which each
    filler is computed alone (by default ``½``, ``√½``, 1 and ``√2`` times the total of each
    hybrid; the additive rule needs them to frame the conductivity of the hybrid).
    ``length``: the tunnelling length; ``conductance``: that of a contact, or a table for the two
    kinds. ``options``: parameters of the model (``packing``, ``orientation``...), which places
    the particles by random addition unless told otherwise."""
    from morphogen.models.granular import Granular

    if len(fillers) != 2:
        raise ValueError("hybrid_study: two fillers")
    pairs = [(float(a), float(b)) for a, b in hybrids]
    if not pairs or any(a <= 0 or b <= 0 for a, b in pairs):
        raise ValueError("hybrids: volume fractions (a, b) of both fillers")
    if realizations < 2:
        raise ValueError("realizations: 2 or more (a test needs their scatter)")
    if names is None:
        names = [str(f.get("shape", "sphere")) for f in fillers]
        if names[0] == names[1]:
            names = [f"{names[0]} 1", f"{names[1]} 2"]
    if alone is None:
        alone = [(a + b) * f for a, b in pairs for f in (0.5, math.sqrt(0.5), 1.0, math.sqrt(2.0))]
    contents = sorted({round(float(c), 12) for c in alone})
    table = pairs + [(c, 0.0) for c in contents] + [(0.0, c) for c in contents]
    options = {"packing": "random", **options}
    logs, gaps = {}, {}
    for k, (a, b) in enumerate(table):
        mixture = [{**fillers[0], "volume_share": a}, {**fillers[1], "volume_share": b}]
        model = Granular(mixture=mixture, volume_fraction=a + b, **options)

        def part(done, k=k):
            if progress is not None:
                progress((k + done) / len(table))

        study = network_study(model, domain, length, realizations=realizations, seed=seed,
                              conductance=conductance, progress=part)  # fmt: skip
        logs[a, b] = study.log10[:, 0].mean(axis=1)
        gaps[a, b] = study.critical_gaps.mean(axis=1)
    tests = synergy(logs, names=names, log10=True, level=level, seed=seed)
    return HybridStudy((str(names[0]), str(names[1])), float(length), logs, gaps, tests)
