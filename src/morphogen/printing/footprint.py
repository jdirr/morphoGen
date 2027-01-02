"""The environmental impact of a printed part, and what its performance costs beside other parts
(theory.md §497).

A screening from the making of the materials to the end of the print: the mass of each material
times the factors of its making, and the electricity of the print, its time times the mean power of
the machine, times the factors of the grid::

    from morphogen.printing import Footprint, compare_footprints, impact_factors

    pla = impact_factors("pla")
    grid = {"GWP": 0.4}  # kg of CO2 per kWh, those of your supplier
    plain = Footprint("plain", {"PLA": (4.92e-3, pla)}, time=2248.0, power=80.0, electricity=grid)
    stayed = Footprint("stayed", {"PLA": (6.49e-3, pla)}, time=2814.0, power=80.0, electricity=grid)
    print(compare_footprints([plain, stayed], [88.0, 934.0], exponent=3.0))

A :class:`Footprint` knows its indicators (any names; :data:`INDICATORS` gives the units of the
usual ones), only those that every one of its factors has. :func:`compare_footprints` divides the
performances by the impacts, and asks the harder question: what would the reference bear, had it
been made heavier until it weighs, or costs the environment, as much as the other part?

Left out: the use and the end of life of the part, its transport, the making and the wear of the
machine, the prints that fail. Count what is thrown away (supports, purges) in the masses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "FACTORS",
    "INDICATORS",
    "Footprint",
    "FootprintComparison",
    "ImpactFactors",
    "compare_footprints",
    "impact_factors",
]

#: The units of the usual indicators (CML baseline method): global warming, acidification and
#: eutrophication
INDICATORS = {"GWP": "kg CO2-eq", "AP": "kg SO2-eq", "EP": "kg PO4-eq"}


@dataclass(frozen=True)
class ImpactFactors:
    """The impacts of a unit (``per``: ``kg`` of a material, or ``kWh`` of electricity): their
    ``values`` by indicator, where they come from (``source``) and what to know of them
    (``note``)."""

    values: Mapping[str, float]
    per: str = "kg"
    source: str = ""
    note: str = ""

    def __post_init__(self):
        if self.per not in ("kg", "kWh"):
            raise ValueError("impact factors: per kg or per kWh")
        values = {str(k): float(v) for k, v in dict(self.values).items()}
        if not values or not np.all(np.isfinite(list(values.values()))):
            raise ValueError("impact factors: a finite value for at least one indicator")
        object.__setattr__(self, "values", values)


#: The factors that come with morphoGen (:func:`impact_factors`)
FACTORS: dict[str, ImpactFactors] = {
    "pla": ImpactFactors(
        {"GWP": 0.620, "AP": 7.26e-3, "EP": 1.38e-3},
        source="Operato et al. (2023), J. Clean. Prod. 387, 135901, as quoted by "
        "Panjalipoursangari et al. (2026)",
        note="granulate, before its spinning into filament",
    ),
    "mycelium_hemp": ImpactFactors(
        {"GWP": 0.788, "AP": 1.50e-3, "EP": 9.61e-4},
        source="Stelzer et al. (2021), Sustainability 13, 11573, divided by the mass of their "
        "brick by Panjalipoursangari et al. (2026)",
        note="composite of hemp shives bound by mycelium, dried",
    ),
    "germany_electricity": ImpactFactors(
        {"GWP": 0.709, "AP": 1.18e-3, "EP": 9.4e-5},
        per="kWh",
        source="deduced from the impacts that Panjalipoursangari et al. (2026) publish, with the "
        "masses and the times of their print files",
        note="their paper names the mix (consumers in Germany, 230 V) and not its factors; the "
        "factors of a grid change from year to year",
    ),
}


def impact_factors(name: str) -> ImpactFactors:
    """The factors of :data:`FACTORS` by their name."""
    try:
        return FACTORS[name.lower()]
    except KeyError:
        known = ", ".join(FACTORS)
        raise ValueError(f"impact factors: one of {known}, got {name!r}") from None


def _factors(value, per: str) -> ImpactFactors:
    if isinstance(value, str):
        value = impact_factors(value)
    elif not isinstance(value, ImpactFactors):
        value = ImpactFactors(value, per)
    if value.per != per:
        raise ValueError(f"footprint: factors per {per}, got factors per {value.per}")
    return value


@dataclass
class Footprint:
    """The impacts of a printed part: its ``name``; its ``materials``, by name a pair of their mass
    (kg) and of their factors (:class:`ImpactFactors`, a name of :data:`FACTORS` or a mapping of
    indicators per kg); the electricity of the print, either its ``time`` (s) and the mean
    ``power`` of the machine (W) or its ``energy`` (kWh), and the factors of the grid
    (``electricity``, likewise per kWh; None only without a time and an energy)."""

    name: str
    materials: Mapping[str, tuple]
    time: float | None = None
    power: float | None = None
    energy: float | None = None
    electricity: ImpactFactors | Mapping[str, float] | str | None = None
    _parts: dict = field(init=False, repr=False)

    def __post_init__(self):
        if (self.time is None) != (self.power is None):
            raise ValueError("footprint: the time of the print (s) and the mean power (W) together")
        if self.time is not None:
            if self.energy is not None:
                raise ValueError("footprint: a time and a power, or an energy")
            if self.time < 0 or self.power < 0:
                raise ValueError("footprint: a time and a power of 0 or more")
            self.energy = self.time * self.power / 3.6e6
        parts = {}
        for key, (mass, factors) in dict(self.materials).items():
            if not mass >= 0:
                raise ValueError(f"footprint: a mass of 0 or more of {key}")
            factors = _factors(factors, "kg")
            parts[key] = {k: float(mass) * v for k, v in factors.values.items()}
        if self.energy is not None:
            if self.energy < 0:
                raise ValueError("footprint: an energy of 0 or more")
            if self.electricity is None:
                raise ValueError("footprint: the factors of the electricity of the print")
            factors = _factors(self.electricity, "kWh")
            parts["electricity"] = {k: self.energy * v for k, v in factors.values.items()}
        if not parts:
            raise ValueError("footprint: at least one material, or an energy")
        self._parts = parts
        if not self.indicators:
            raise ValueError("footprint: no indicator that all the factors have")

    @property
    def mass(self) -> float:
        """The mass of the materials (kg)."""
        return float(sum(mass for mass, _ in self.materials.values()))

    @property
    def indicators(self) -> list[str]:
        """The indicators that all the factors have, in the order of the first."""
        first, *others = self._parts.values()
        return [k for k in first if all(k in other for other in others)]

    @property
    def contributions(self) -> dict[str, dict[str, float]]:
        """The impacts of each material and of the electricity, by indicator."""
        return {part: {k: v[k] for k in self.indicators} for part, v in self._parts.items()}

    @property
    def impacts(self) -> dict[str, float]:
        """The impacts of the part, by indicator."""
        return {k: sum(v[k] for v in self._parts.values()) for k in self.indicators}

    def share(self, part: str, indicator: str = "GWP") -> float:
        """The share of a material, or of the ``electricity``, in an impact."""
        return self._parts[part][indicator] / self.impacts[indicator]

    def __str__(self) -> str:
        lines = [f"{self.name}: {1e3 * self.mass:.4g} g"]
        if self.energy is not None:
            lines[0] += f", {self.energy:.3g} kWh"
        for k, total in self.impacts.items():
            shares = ", ".join(f"{part} {v[k] / total:.0%}" for part, v in self._parts.items()
                               if total)  # fmt: skip
            lines.append(f"  {k} {total:.3g} {INDICATORS.get(k, '')}".rstrip() + f" ({shares})")
        return "\n".join(lines)


@dataclass
class FootprintComparison:
    """Parts beside a reference (:func:`compare_footprints`): ``rows``, for each part its ``name``,
    its ``mass`` and its ``performance`` over those of the reference; by indicator, its ``impact``
    over that of the reference and the ``ratio`` of the performance to the impact; and what remains
    of its gain against the reference made heavier, ``equal_mass`` and, by indicator,
    ``equal_impact``: above 1, the part is the better one."""

    rows: list[dict]
    reference: str
    exponent: float

    def __str__(self) -> str:
        keys = list(self.rows[0]["impact"]) if self.rows else []
        head = ["", "mass", "performance", *(f"{k}" for k in keys), *(f"per {k}" for k in keys),
                "equal mass", *(f"equal {k}" for k in keys)]  # fmt: skip
        table = [head]
        for row in self.rows:
            values = [row["mass"], row["performance"], *row["impact"].values(),
                      *row["ratio"].values(), row["equal_mass"],
                      *row["equal_impact"].values()]  # fmt: skip
            table.append([row["name"], *(f"{v:.3g}" for v in values)])
        widths = [max(len(line[c]) for line in table) for c in range(len(head))]
        lines = ["  ".join(x.rjust(w) if c else x.ljust(w)
                           for c, (x, w) in enumerate(zip(line, widths, strict=True)))
                 for line in table]  # fmt: skip
        return "\n".join(
            [f"over {self.reference}; equal: against it made heavier, its performance as its mass "
             f"to the power {self.exponent:g}", *lines]
        )  # fmt: skip


def compare_footprints(parts, performances, *, reference: int = 0,
                       exponent: float = 1.0) -> FootprintComparison:  # fmt: skip
    """Parts (:class:`Footprint`) and their ``performances`` (a load, a stiffness, an energy) beside
    one of them, the ``reference``.

    The ratio of the gain in performance to the growth of an impact favours any part whose
    performance grows faster than its mass, and a thicker reference does so too: its performance
    goes as its mass to the power ``exponent``: 1 for a stiffness or a strength in tension, 3 for
    the buckling of walls made thicker, 2 for that of round struts. ``equal_mass`` and
    ``equal_impact`` divide the performance of a part by that of the reference thickened to its mass
    or its impact (the time of its print taken to grow as its mass)."""
    parts, loads = list(parts), np.asarray(performances, dtype=float)
    if loads.shape != (len(parts),) or not len(parts):
        raise ValueError("compare: one performance for each part")
    if not np.all(loads > 0):
        raise ValueError("compare: positive performances")
    base = parts[reference]
    keys = [k for k in base.indicators if all(k in p.indicators for p in parts)]
    rows = []
    for part, load in zip(parts, loads, strict=True):
        gain, mass = float(load / loads[reference]), part.mass / base.mass
        impact = {k: part.impacts[k] / base.impacts[k] for k in keys}
        rows.append({
            "name": part.name, "mass": mass, "performance": gain, "impact": impact,
            "ratio": {k: gain / v for k, v in impact.items()},
            "equal_mass": gain / mass**exponent,
            "equal_impact": {k: gain / v**exponent for k, v in impact.items()},
        })  # fmt: skip
    return FootprintComparison(rows, base.name, float(exponent))
