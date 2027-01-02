"""The resistance of a material apart from that of the electrodes: two spacings or more.

The resistance read between two electrodes a distance ``L`` apart on a bar of section ``A`` is

    R(L) = R_c + ρ L / A

``R_c`` that of the two contacts (the electrode, the skin of polymer that covers the particles),
``ρ`` the resistivity of the material. One spacing cannot tell them apart, and ``R A / L`` then
overstates the resistivity; readings at two spacings or more can, as in the transmission line
method (Reeves & Harrison 1982, who add the spreading of the current under wide electrodes).

:func:`electrode_contacts` takes the readings of each spacing and gives both parts with their
intervals: the line through the means of the spacings, the error that of the scatter of the
repeats at each (:mod:`morphogen.homogenization.repeats`), which spares the assumption that
short and long spacings scatter alike. It says so when the scatter leaves one of them
undetermined, when contacts come out negative (the specimens differ, or the current does not
run straight from one electrode to the other: a spacing that is not large against the
thickness), and when more than two spacings do not lie on a line. A spacing with a single
reading has no scatter of its own: the error is then that of all the readings about the line.

Theory notes §493."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.homogenization.repeats import Estimate, Repeats, Sample, interval

__all__ = ["ElectrodeContacts", "electrode_contacts", "parse_spacings", "read_spacings"]

#: The draws of the means for the interval of the share of the contacts
_DRAWS = 20_000


@dataclass(frozen=True)
class ElectrodeContacts:
    """The two parts of the resistance between electrodes (:func:`electrode_contacts`): that of
    the ``contacts`` (both together), the ``slope`` of the resistance with the spacing, the
    ``resistivity`` (None without the section of the specimens), all with their intervals at
    the ``level`` of confidence; at each of the ``spacings``, the mean ``resistances`` and the
    ``shares`` of the contacts in them; the ``notes`` on what the readings do not tell."""

    spacings: np.ndarray
    resistances: np.ndarray
    contacts: Estimate
    slope: Estimate
    shares: tuple[Estimate, ...]
    section: float | None
    level: float
    notes: tuple[str, ...] = ()

    @property
    def resistivity(self) -> Estimate | None:
        return None if self.section is None else self.slope.scaled(self.section)

    @property
    def conductivity(self) -> Estimate | None:
        """The inverse of the resistivity; its interval is open above when the resistivity may
        vanish, and it is None when the slope is not positive."""
        rho = self.resistivity
        if rho is None or not rho.value > 0:
            return None
        return Estimate(1.0 / rho.value, 1.0 / rho.high, 1.0 / rho.low if rho.low > 0 else math.inf)

    def rows(self) -> list[dict]:
        """A row per spacing: the mean resistance, the part of the contacts and, with the
        section, the apparent resistivity ``R A / L`` that one spacing alone gives."""
        out = []
        for length, mean, share in zip(self.spacings, self.resistances, self.shares, strict=True):
            row = {"spacing": float(length), "resistance": float(mean), "contacts": share.value,
                   "contacts_low": share.low, "contacts_high": share.high}  # fmt: skip
            if self.section is not None:
                row["apparent_resistivity"] = float(mean * self.section / length)
            out.append(row)
        return out

    def to_dict(self) -> dict:
        out = {"contacts": self.contacts.to_dict(), "slope": self.slope.to_dict(),
               "level": self.level}  # fmt: skip
        for name in ("resistivity", "conductivity"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value.to_dict()
        return out | {"spacings": self.rows(), "notes": list(self.notes)}

    def text(self) -> str:
        """The result in words."""
        percent = f"{100 * self.level:g} %"
        lines = [f"contacts: {self.contacts.text(percent)}",
                 f"material, per unit of spacing: {self.slope.text(percent)}"]  # fmt: skip
        if self.resistivity is not None:
            lines.append(f"resistivity: {self.resistivity.text(percent)}")
        for length, share in zip(self.spacings, self.shares, strict=True):
            lines.append(f"at a spacing of {length:g}, the contacts make "
                         f"{100 * share.value:.0f} % of the resistance")  # fmt: skip
        return "\n".join(lines + [f"note: {note}" for note in self.notes])


def electrode_contacts(readings: Mapping, *, section: float | None = None, level: float = 0.95,
                       seed: int = 0) -> ElectrodeContacts:  # fmt: skip
    """The resistance of the electrodes and that of the material from the ``readings`` at each
    spacing ``{spacing: values}`` (a list of repeats, or
    :class:`~morphogen.homogenization.repeats.Repeats`); two spacings at least. ``section``: the
    area of the section of the specimens, for the resistivity. ``seed``: of the draws that give
    the interval of the share of the contacts."""
    if not 0 < level < 1:
        raise ValueError("level: between 0 and 1")
    if section is not None and not section > 0:
        raise ValueError("section: a positive area")
    data = {float(k): v for k, v in readings.items()}
    x = np.array(sorted(data))
    if len(x) < 2 or not x[0] > 0:
        raise ValueError("electrode_contacts: two positive spacings or more")
    values = [data[v] for v in x]
    samples = [Sample.of(v) for v in values]
    means = np.array([s.mean for s in samples])
    if not np.all(means > 0):
        raise ValueError("electrode_contacts: positive resistances")
    count = np.array([s.dof + 1.0 for s in samples])
    notes = []
    # the line through the means, each weighted by its repeats: linear forms of the means
    centre = float(count @ x / count.sum())
    spread = float(count @ (x - centre) ** 2)
    slope = count * (x - centre) / spread
    contacts = count / count.sum() - centre * slope
    fitted = float(contacts @ means) + float(slope @ means) * x
    if any(math.isnan(s.error) for s in samples):  # the scatter of all about the line
        within = sum((s.error**2 * n * s.dof for s, n in zip(samples, count, strict=True)
                      if s.dof > 0))  # fmt: skip
        dof = float(count.sum()) - 2.0
        scatter = math.sqrt((within + float(count @ (means - fitted) ** 2)) / dof) if dof else 0.0
        if dof:
            notes.append("a spacing with a single reading: the error is that of all the readings "
                         "about the line")  # fmt: skip
            each = [scatter * math.sqrt(float(w**2 @ (1.0 / count))) for w in (contacts, slope)]
            parts = [interval([(1.0, Sample(float(w @ means), e, dof))], level)
                     for w, e in zip((contacts, slope), each, strict=True)]  # fmt: skip
            draws = _draws(means, scatter / np.sqrt(count), np.full(len(x), dof), seed, True)
        else:
            notes.append("one reading at each of two spacings: no error can be given")
            parts = [Estimate(float(w @ means), -math.inf, math.inf) for w in (contacts, slope)]
            draws = None
    else:
        parts = [interval(zip(w, samples, strict=True), level) for w in (contacts, slope)]
        errors = np.array([s.error for s in samples])
        draws = _draws(means, errors, np.array([s.dof for s in samples]), seed, False)
        if len(x) > 2:
            off = np.abs(means - fitted)
            worst = int(np.argmax(off / np.maximum(errors, 1e-300)))
            if off[worst] > 3.0 * errors[worst] and off[worst] > 1e-9 * means[worst]:
                notes.append(f"the spacings do not lie on a line: {means[worst]:.3g} at "
                             f"{x[worst]:g} for {fitted[worst]:.3g}")  # fmt: skip
    both, material = parts
    shares = []
    for length in x:
        share = both.value / (both.value + material.value * length)
        low, high = -math.inf, math.inf
        if draws is not None:
            a, b = draws @ contacts, draws @ slope
            q = 0.5 * (1.0 - level)
            low, high = (float(v) for v in np.quantile(a / (a + b * length), [q, 1.0 - q]))
        shares.append(Estimate(float(share), low, high))
    if material.high <= 0:
        notes.append("the resistance falls as the spacing grows: the specimens differ")
    elif not material.low > 0:
        notes.append("the resistivity is not determined: at this scatter, the resistance may not "
                     "depend on the spacing (more repeats, or spacings further apart)")  # fmt: skip
    if both.high < 0:
        notes.append("negative contacts: the specimens differ, or the current does not run "
                     "straight between the electrodes")  # fmt: skip
    elif not both.low > 0:
        notes.append("the contacts are not told apart from zero")
    return ElectrodeContacts(x, means, both, material, tuple(shares), section, level, tuple(notes))


def _draws(means, errors, dof, seed: int, pooled: bool) -> np.ndarray:
    """Means drawn within their errors by Student's laws (one scatter for all: ``pooled``)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((_DRAWS, len(means)))
    if pooled:
        noise /= np.sqrt(rng.chisquare(dof[0], (_DRAWS, 1)) / dof[0])
    else:
        noise /= np.sqrt(rng.chisquare(dof, (_DRAWS, len(means))) / dof)
    return means + errors * noise


def read_spacings(path: str | Path) -> dict[str, dict]:
    """The readings of a CSV file by material: the columns ``spacing`` and ``resistance`` (a row
    per reading), or ``spacing``, ``mean``, ``std`` and ``n``; a first column of names, if there
    is one before the spacings, tells the materials apart (``""`` without it)."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        return parse_spacings(file.read())


def parse_spacings(text: str) -> dict[str, dict]:
    """The readings of the text of a file (:func:`read_spacings`)."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) < 2:
        raise ValueError("spacings: a line of names, then one line per reading")
    separator = next((c for c in (";", "\t") if c in lines[0]), ",")
    rows = [[v.strip() for v in row] for row in csv.reader(lines, delimiter=separator)]
    head = [name.lower() for name in rows[0]]

    def number(value: str) -> float:
        return float(value.replace(",", ".")) if separator != "," else float(value)

    try:
        number(rows[1][0])
        first = 0
    except ValueError:
        first = 1
    if len(head) < first + 2:
        raise ValueError("spacings: a column of spacings and one of resistances")
    given = all(name in head[first:] for name in ("mean", "std", "n"))
    out: dict[str, dict] = {}
    for k, row in enumerate(rows[1:], start=2):
        try:
            one = out.setdefault(row[0] if first else "", {})
            spacing = number(row[first])
            if given:
                mean, std, n = (number(row[head.index(name)]) for name in ("mean", "std", "n"))
                if spacing in one:
                    raise ValueError("a spacing given twice")
                one[spacing] = Repeats(mean, std, int(n))
            else:
                one.setdefault(spacing, []).append(number(row[first + 1]))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"spacings: line {k}: {exc}") from None
    return out
