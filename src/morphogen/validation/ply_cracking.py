"""Cross-ply laminates whose 90° plies crack in tension fatigue, against the cracked plies of
:mod:`morphogen.laminates.cracking`: the stiffness at the density of cracks and the share of
delaminations that were measured, and the growth of the cracks.

**TU Delft** (Li, Benedictus & Zarouchas 2022, Int. J. Fatigue 159, 106811; the data
doi:10.4121/21222371, CC0): 26 coupons of F6376C-HTS carbon–epoxy (plies of 0.125 mm), 25 mm
wide, under tension at ``R = 0.1`` and 5 Hz, :data:`LEVELS`: ``[0₂/90₄]s`` (``"thick"``: a
block of 1 mm at 90°) and ``[0/90₂]s`` (``"thin"``: 0.5 mm). Every 500 cycles, the cracks
counted on both edges over about 80 mm, the share of the 0/90 interfaces seen open on the
edges (the *interlaminar crack ratio*, of the thick ones; the thin ones hardly delaminate) and
the modulus from the mean strain of the face by image correlation. The seven thick coupons at
70 % of the strength are those of Li et al. (2020, Int. J. Fatigue 140, 105820;
doi:10.4121/12927974). :func:`fetch` downloads the workbooks (:data:`FILES`) and
:func:`specimens` reads them. As published, the sheet of the modulus of the thin laminates at
70 % repeats that at 77 %: these two have no history of their modulus here, only its values
against the density (their Fig. 14b).

The edges overstate the delamination: at the saturation of the cracks the first article puts
the area delaminated at about 5 % of the gauge region (from Poisson's ratio, which it correlates
with C-scans) where the edges are open over 15 to 80 % of its length. The laminate with its
cracks alone and the one with the share of the edges over its whole width therefore bracket the
one tested (:func:`compare_stiffness`).

**NASA** (:data:`NASA_L1S19`; Table A.1 of Chiachío et al. 2014, Int. J. Fatigue 70, 361, from
the *CFRP Composites Data Set* of Saxena, Goebel, Larrosa & Chang, NASA Ames, 2008): the density
of cracks and the modulus of a ``[0₂/90₄]s`` coupon of T700G/epoxy (plies of 0.15 mm), notched,
at 31.13 kN and ``R = 0.14``. Its delaminations are not in the table.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

__all__ = [
    "FILES",
    "LEVELS",
    "NASA_L1S19",
    "GrowthRow",
    "Specimen",
    "StiffnessRow",
    "compare_stiffness",
    "fetch",
    "growth_of",
    "laminate",
    "predict_growth",
    "specimens",
]

_URL = "https://data.4tu.nl/file/8d51d1a8-c56e-486c-bf0b-2e3307834fed/"
#: The workbooks read: their identifier, size and MD5 sum in the record
FILES = {
    "Figure 2.xlsx": ("9ddf4cd2-6f2b-4f40-a8b1-d586a3e8495c", 88756,
                      "3542cd6399e30a7c1eed59647a90d095"),
    "Figure 3.xlsx": ("fe460932-bba3-4fd9-bd80-f97cbb741375", 84535,
                      "faf46f03c2361b2f3a3369db3fbe081a"),
    "Figure 8.xlsx": ("7fbd4921-825d-40f4-b8ba-d1bad294c874", 71722,
                      "35b938a80db7f8b84d3f7ae9e9c2e365"),
    "Figure 9.xlsx": ("af6e4c9e-4206-4e8f-a1ea-09b1e0023e2d", 150462,
                      "5875ef52a2230940b19df2b7ed002c22"),
    "Figure 12(a).xlsx": ("fdfe6c65-bc40-4a20-b1a9-ea87985a6d9a", 71066,
                          "96b991776cc9e0b945d7063a3a632c2d"),
    "Figure 14(b).xlsx": ("470f1b06-e64a-4f19-a89d-29749e82a255", 102289,
                          "c6c76a460c0b2f7b3c3d15ce7930ed34"),
}  # fmt: skip

#: The largest stress of the cycles (MPa) by laminate and percentage of its strength (Table 2)
LEVELS = {
    "thick": {74: 533.0, 70: 507.0, 66: 480.0, 63: 453.0},
    "thin": {77: 613.0, 70: 560.0, 63: 507.0},
}
RATIO = 0.1

#: The specimen L1S19: the cycles, the density of cracks (1/mm) and the modulus over that of
#: the sound coupon
NASA_L1S19 = {
    "cycles": (1e1, 1e2, 1e3, 1e4, 2e4, 3e4, 4e4, 5e4, 6e4, 7e4, 8e4, 9e4, 1e5),
    "density": (0.0982, 0.1110, 0.1174, 0.2085, 0.2696, 0.3050, 0.3555, 0.3964, 0.4023, 0.4021,
                0.4070, 0.4185, 0.4245),
    "stiffness": (0.954, 0.939, 0.930, 0.924, 0.902, 0.899, 0.888, 0.881, 0.896, 0.872, 0.877,
                  0.885, 0.880),
}  # fmt: skip


@cache
def laminate(name: str):
    """The laminate ``"thick"`` (``[0₂/90₄]s``) or ``"thin"`` (``[0/90₂]s``) of TU Delft, of
    the constants of their Table 1, or that of NASA's coupon (``"nasa"``, ``[0₂/90₄]s``; Table
    A.2 of Chiachío et al. 2014), in N, mm and MPa."""
    from morphogen.laminates import Laminate, Ply

    if name == "nasa":
        ply = Ply.orthotropic("T700G/epoxy", E1=127.55e3, E2=8.41e3, G12=6.20e3, G23=2.82e3,
                              nu12=0.31, thickness=0.15, density=1.6e-9)  # fmt: skip
    elif name in LEVELS:
        ply = Ply.orthotropic("F6376C-HTS", E1=142.0e3, E2=9.1e3, G12=5.2e3, G23=3.5e3,
                              nu12=0.27, thickness=0.125, density=1.6e-9)  # fmt: skip
    else:
        raise ValueError(f"{name}: not one of thick, thin and nasa")
    zeros = 1 if name == "thin" else 2
    return Laminate([(ply, 0.0)] * zeros + [(ply, 90.0)] * 2 * zeros, symmetric=True)


@cache
def growth_of(name: str):
    """The :class:`~morphogen.laminates.cracking.CrackGrowth` of the 90° block of a
    :func:`laminate`, without delamination or stresses of the cure."""
    from morphogen.laminates.cracking import CrackGrowth

    return CrackGrowth(laminate(name))


# -- the record --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Specimen:
    """A coupon of TU Delft: its ``laminate`` (``"thick"`` or ``"thin"``), the ``level`` of its
    largest stress (% of the strength), its ``number`` in the article, and what was measured,
    arrays of two columns: ``density`` (cycles, cracks per mm), ``stiffness`` (cycles, modulus
    over the first one; None for the thin ones at 70 %), ``opened`` (cycles, share of the
    interfaces open on the edges; None where not measured) and ``pairs`` (density, modulus;
    thin ones only)."""

    laminate: str
    level: int
    number: int
    density: np.ndarray
    stiffness: np.ndarray | None = None
    opened: np.ndarray | None = None
    pairs: np.ndarray | None = None

    @property
    def stress(self) -> float:
        """The largest stress of its cycles (MPa)."""
        return LEVELS[self.laminate][self.level]

    @property
    def load(self) -> np.ndarray:
        """The largest resultants of its cycles (N/mm)."""
        return np.array([self.stress * laminate(self.laminate).thickness, 0.0, 0.0])

    def at(self, cycles: float, quantity: str = "stiffness", window: float = 0.0) -> float:
        """The mean of a measured ``quantity`` over the cycles within ``window`` of these
        (interpolated where the window holds none)."""
        x, y = getattr(self, quantity).T
        near = np.abs(x - cycles) <= window
        return float(y[near].mean() if near.any() else np.interp(cycles, x, y))


def fetch(directory, *, timeout: float = 120.0) -> dict[str, Path]:
    """The workbooks of :data:`FILES` in ``directory``, downloaded where missing or where their
    MD5 sum is not the record's (0.6 MB): their paths by name."""
    from morphogen.validation.multiaxial_fatigue import _download

    folder = Path(directory)
    return {name: _download(_URL + key, folder / name, size, md5, timeout)
            for name, (key, size, md5) in FILES.items()}  # fmt: skip


def _columns(rows, first: int) -> np.ndarray:
    """The numbers of two neighbouring columns of a sheet, some of them written as text."""
    out = []
    for row in rows[2:]:
        try:
            out.append((float(row[first]), float(row[first + 1])))
        except (IndexError, TypeError, ValueError):  # a heading, a unit or an empty cell
            continue
    return np.array(out).reshape(-1, 2)


def specimens(directory) -> list[Specimen]:
    """The 26 coupons of the workbooks of ``directory`` (see :func:`fetch`)."""
    from morphogen.validation.alsi_foam import read_xlsx

    def book(name):
        """The sheets by the percentage of their name; the only one of Fig. 14(b) by 0."""
        sheets = read_xlsx(Path(directory) / name)
        return {int(s[:2]) if s[:2].isdigit() else 0: rows for s, rows in sheets.items()}

    counts = {"thick": {74: 3, 70: 7, 66: 6, 63: 4}, "thin": {77: 2, 70: 2, 63: 2}}
    density = {"thick": (book("Figure 8.xlsx"), 3), "thin": (book("Figure 9.xlsx"), 4)}
    stiffness = {"thick": book("Figure 2.xlsx"), "thin": book("Figure 3.xlsx")}
    edges, pairs = book("Figure 12(a).xlsx"), book("Figure 14(b).xlsx")[0]
    out = []
    for name, levels in counts.items():
        sheets, step = density[name]
        for level, count in levels.items():
            for k in range(count):
                opened = _columns(edges[level], 2 * k) if name == "thick" else None
                measured = None
                if (name, level) != ("thin", 70):  # that sheet repeats the one at 77 %
                    measured = _columns(stiffness[name][level], 2 * k)
                out.append(Specimen(
                    name, level, k + 1, _columns(sheets[level], step * k), measured,
                    opened if opened is not None and len(opened) else None,
                    _columns(pairs, 4 * [77, 70, 63].index(level) + 2 * k)
                    if name == "thin" else None))  # fmt: skip
    return out


# -- the comparisons ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StiffnessRow:
    """A coupon at a density of cracks (1/mm) and a share of its interfaces ``opened`` on the
    edges: its modulus over that of the sound coupon ``measured``, that computed with its
    ``cracks`` alone, and with the share of the ``edges`` over the whole width."""

    specimen: Specimen
    density: float
    opened: float
    measured: float
    cracks: float
    edges: float


def compare_stiffness(tested: Iterable[Specimen], *, part: float = 1.0) -> list[StiffnessRow]:
    """The modulus measured against that computed, nothing fitted.

    A thick coupon at ``part`` of the cycles to its last count of cracks (their saturation),
    its modulus averaged over 4 % of them on each side; a thin one at every density counted,
    its modulus averaged over the readings at that density."""
    from morphogen.laminates.cracking import CrackedLaminate

    out = []
    for s in tested:
        curve = growth_of(s.laminate)
        if s.laminate == "thin":
            for rho in np.unique(s.pairs[:, 0]):
                value = float(s.pairs[s.pairs[:, 0] == rho, 1].mean())
                alone = float(curve.modulus(rho))
                out.append(StiffnessRow(s, float(rho), 0.0, value, alone, alone))
            continue
        if s.opened is None:
            continue
        last = s.density[-1, 0]
        n = part * last
        rho, share = s.at(n, "density"), s.at(n, "opened")
        plate = laminate(s.laminate)
        both = CrackedLaminate(plate, {-1: rho}, {-1: min(share, 0.99)}).membrane()["Ex"]
        sound = plate.membrane()["Ex"]
        out.append(StiffnessRow(s, rho, share, s.at(n, window=0.04 * last),
                                float(curve.modulus(rho)), both / sound))  # fmt: skip
    return out


@dataclass(frozen=True)
class GrowthRow:
    """What a law of growth makes of a coupon, ``fitted`` to it or not: the mean ``bias`` and
    the root mean square ``rms`` of the densities computed less those counted (1/mm), and, up to
    its last count, those of its modulus over that of the sound coupon, with its cracks alone
    (``stiffness_bias``, ``stiffness_rms``; None where the modulus has no history)."""

    specimen: Specimen
    fitted: bool
    bias: float
    rms: float
    stiffness_bias: float | None
    stiffness_rms: float | None


def predict_growth(tested: Iterable[Specimen], levels: Iterable[int]):
    """The law of growth fitted to the coupons of one laminate at the ``levels`` given (% of its
    strength), and what it makes of all of them: the
    :class:`~morphogen.laminates.cracking.GrowthFit` and a :class:`GrowthRow` per coupon."""
    from morphogen.laminates.cracking import fit_growth

    tested, levels = list(tested), set(levels)
    if len({s.laminate for s in tested}) != 1:
        raise ValueError("the coupons of one laminate")
    curve = growth_of(tested[0].laminate)
    law = fit_growth([
        {"growth": curve, "N": s.load, "ratio": RATIO, "cycles": s.density[:, 0],
         "density": s.density[:, 1]} for s in tested if s.level in levels])  # fmt: skip

    def spread(error):
        return float(error.mean()), math.sqrt(float(np.mean(error**2)))

    rows = []
    for s in tested:
        given = (s.load, RATIO, law.coefficient, law.exponent)
        cracks = spread(curve.under_cycles(s.density[:, 0], *given) - s.density[:, 1])
        modulus = (None, None)
        if s.stiffness is not None:
            history = s.stiffness[s.stiffness[:, 0] <= s.density[-1, 0]]
            density = curve.under_cycles(history[:, 0], *given)
            modulus = spread(curve.modulus(density) - history[:, 1])
        rows.append(GrowthRow(s, s.level in levels, *cracks, *modulus))
    return law, rows
