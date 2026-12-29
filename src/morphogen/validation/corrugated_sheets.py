"""Steel sheets with one corrugated track hardened by laser, pulled under a camera (Wang 2022):
their force curves and strain maps against the finite elements of :mod:`morphogen.laser`.

Chapter 5 of the thesis treats sheets of an annealed 0.23 C steel (1 mm thick, their gauge
5 mm wide) with two lasers at once: a track of martensite through the thickness, a sine along
the pull, whose amplitude and period make the six samples of :data:`SAMPLES`. It gives their
force curves (its Fig. 5-6) and, for four of them, the strain along the pull at up to six
mean strains (its Fig. 5-7). morphoGen read both off the figures, and ships the numbers:
:func:`force_curve` and :func:`strain_maps`.

:func:`pulled` computes a sample by finite elements, with the laws of the annealed steel
and of the martensite in the thesis (:func:`laws`), or with others.
:meth:`Pulled.stress` is to be set against the force curve and :meth:`Pulled.fit` against a map:
with these laws the maps agree, and the tests carry 1.15 to 1.22 times the computed force (theory
notes, §440).

Z. Wang (2022), Architecturation de tôles métalliques par traitement laser localisé, PhD thesis,
HESAM Université, https://pastel.hal.science/tel-04041478; Z. Wang, O. Bouaziz, J.
Dirrenberger, P. Lapouge (2023), steel research international 94, 2200695,
doi:10.1002/srin.202200695.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

if TYPE_CHECKING:
    from morphogen.laser import FlowLaw

SOURCE = (
    "Z. Wang (2022), Architecturation de tôles métalliques par traitement laser localisé, PhD "
    "thesis, HESAM Université, tel-04041478"
)


@dataclass(frozen=True)
class Sheet:
    """A sample: the ``amplitude`` and the ``period`` of its track (mm; None: straight), the
    ``width`` of the track (mm), and the tensile ``strength`` measured (MPa) with its
    ``scatter``."""

    amplitude: float
    period: float | None
    width: float
    strength: float
    scatter: float


#: The samples of the thesis (its Tables 2-7 and 5-2). Its Fig. 5-7 calls "Sample 6, P = 30 mm"
#: the sample 5 of the table.
SAMPLES = {
    1: Sheet(0.0, None, 1.20, 878.0, 10.0),
    2: Sheet(0.5, 15.0, 1.19, 868.0, 7.0),
    3: Sheet(1.0, 15.0, 1.15, 860.0, 30.0),
    4: Sheet(1.5, 15.0, 1.10, 843.0, 39.0),
    5: Sheet(1.5, 30.0, 1.16, 870.0, 18.0),
    6: Sheet(1.5, 10.0, 1.01, 778.0, 53.0),
}
#: The width and the thickness of the gauge (mm; the thickness is that of the sheet, nominal)
WIDTH, THICKNESS = 5.0, 1.0
#: The samples whose maps are shipped, and the mean strains printed above the pictures
MAPS = {2: (0.01, 0.03, 0.06, 0.09), 4: (0.01, 0.03, 0.06, 0.09, 0.11),
        5: (0.01, 0.03, 0.06, 0.09, 0.11)}  # fmt: skip
#: The strain windows (mm) that blur a computed map as the reading blurs a measured one
WINDOW = 1.6
_SPACING = 0.25


@lru_cache(maxsize=2)
def _table(name: str) -> np.ndarray:
    path = resources.files("morphogen.validation") / "data" / f"corrugated_sheets_{name}.csv"
    rows = [v for v in path.read_text(encoding="utf-8").splitlines() if not v.startswith("#")]
    return np.genfromtxt(rows[1:], delimiter=",")


def force_curve(sample: int) -> tuple[np.ndarray, np.ndarray]:
    """The engineering strain and the nominal stress (MPa) of a ``sample`` (:data:`SAMPLES`; 0:
    the annealed steel alone), read off Fig. 5-6 of the thesis."""
    table = _table("curves")
    rows = table[table[:, 0] == sample]
    if not len(rows):
        raise ValueError(f"force_curve: 0 or one of {tuple(SAMPLES)}")
    return rows[:, 1].copy(), rows[:, 2].copy()


@dataclass(frozen=True)
class StrainMaps:
    """The nominal strain along the pull of a ``sample`` at the ``points`` ``(n, 2)`` (mm, along
    and across the undeformed sheet), a row a picture, ``averages`` the mean strains printed
    above them: ``printed``, read from the colours (NaN where they do not reach, along the
    edges), and ``correlated``, from the speckle under the colours correlated again."""

    sample: int
    averages: tuple[float, ...]
    points: np.ndarray
    printed: np.ndarray
    correlated: np.ndarray


def strain_maps(sample: int) -> StrainMaps:
    """The strain maps of a ``sample`` (one of :data:`MAPS`), read off Fig. 5-7 of the thesis."""
    if sample not in MAPS:
        raise ValueError(f"strain_maps: one of {tuple(MAPS)}")
    table = _table("maps")
    rows = table[table[:, 0] == sample]
    values = rows[:, 3 : 3 + 2 * len(MAPS[sample])].T
    return StrainMaps(sample, MAPS[sample], rows[:, 1:3].copy(), values[::2], values[1::2])


@dataclass(frozen=True)
class MapFit:
    """A computed map laid on a measured one (:meth:`Pulled.fit`): the ``mean`` strain, the
    root mean square ``error`` between the two, their ``correlation``, and the ``contrast``, the
    slope of the measured strains against the computed ones (1: the same; less: the track
    computed holds the sheet too much). The track lies ``offset`` (mm) off the middle of the
    sheet, ``phase`` (mm) along its period at x = 0, and a length along the picture is
    ``scale`` times the true one. ``measured`` and ``computed``: the nominal stresses (MPa) at
    this mean strain (NaN past the end of the force curve). ``strain``: the computed strains at
    the points of the map."""

    mean: float
    error: float
    correlation: float
    contrast: float
    offset: float
    phase: float
    scale: float
    measured: float
    computed: float
    strain: np.ndarray


@dataclass(frozen=True)
class Pulled:
    """A sample pulled by finite elements (:func:`pulled`), its track at each of the
    ``offsets`` (mm) from the middle of the sheet: the mean ``strains`` ``(offsets, steps)`` over
    a period, the nominal ``stresses`` (MPa) and the ``maps`` ``(offsets, steps, along,
    across)`` of the strain along the pull over this period, blurred as a measured one (none for
    the straight track, whose strain is uniform)."""

    sample: int
    offsets: tuple[float, ...]
    strains: np.ndarray
    stresses: np.ndarray
    maps: np.ndarray | None

    def stress(self, strain, offset: float | None = None) -> np.ndarray:
        """The nominal stress (MPa) at the mean ``strain``; ``offset``: by default the first."""
        at = [np.interp(strain, e, s) for e, s in zip(self.strains, self.stresses, strict=True)]
        if offset is None or len(at) == 1:
            return at[0]
        return _between(self.offsets, at, offset)

    def _maps(self, strain: float) -> np.ndarray:
        """The maps ``(offsets, along, across)`` at a mean strain, a column of the next period
        on each side along the pull."""
        out = []
        for e, m in zip(self.strains, self.maps, strict=True):
            k = int(np.clip(np.searchsorted(e, strain), 1, len(e) - 1))
            w = (strain - e[k - 1]) / (e[k] - e[k - 1])
            out.append((1.0 - w) * m[k - 1] + w * m[k])
        return np.pad(np.stack(out), ((0, 0), (1, 1), (0, 0)), mode="wrap")

    def fit(self, maps: StrainMaps, picture: int, *, printed: bool = False) -> MapFit:
        """Lay the computed map on the ``picture`` (from 0) of the measured ``maps``, the
        ``printed`` strain or the correlated one: the place of the track along the pull and, with
        two offsets or more, across it, and the scale of the picture along the pull, by least
        squares; the mean strains made equal over the points of the picture."""
        if maps.sample != self.sample or SAMPLES[self.sample].period is None:
            raise ValueError("fit: the maps of the same corrugated sample")
        seen = (maps.printed if printed else maps.correlated)[picture]
        valid = np.isfinite(seen)
        x, y = maps.points.T
        period, target = SAMPLES[self.sample].period, float(seen[valid].mean())
        lowest, highest = min(self.offsets), max(self.offsets)
        across = y / _SPACING - 0.5

        def model(q, table):
            along = ((x / q[0] + q[1]) % period) / _SPACING + 0.5
            at = [map_coordinates(m, [along, across], order=1, mode="nearest") for m in table]
            return at[0] if len(at) == 1 else _between(self.offsets, at, q[2])

        def solve(start, table):
            low, high = [0.95, -np.inf, lowest - 1e-9], [1.05, np.inf, highest + 1e-9]
            return least_squares(
                lambda q: (model(q, table) - seen)[valid], start, x_scale=[0.02, 1.0, 0.2],
                diff_step=1e-3, bounds=(low, high),
            )  # fmt: skip

        mean, table = target, self._maps(target)
        starts = [(1.0, p, o) for p in np.arange(12) * period / 12
                  for o in {lowest, 0.5 * (lowest + highest), highest}]  # fmt: skip
        best = min(starts, key=lambda q: float(((model(q, table) - seen)[valid] ** 2).sum()))
        for _ in range(3):
            best = solve(best, table).x
            mean += target - float(model(best, table)[valid].mean())
            table = self._maps(mean)
        strain = model(best, table)
        a, b = strain[valid], seen[valid]
        offset = float(best[2])
        return MapFit(
            mean, float(np.sqrt(np.mean((a - b) ** 2))), float(np.corrcoef(a, b)[0, 1]),
            float(np.polyfit(a, b, 1)[0]), offset, float(best[1] % period), float(best[0]),
            float(np.interp(mean, *force_curve(self.sample), right=np.nan)),
            float(self.stress(mean, offset)),
            strain,
        )  # fmt: skip


def _between(places, values, place: float):
    """Linear interpolation of the arrays ``values`` given at the increasing ``places``."""
    k = int(np.clip(np.searchsorted(places, place), 1, len(places) - 1))
    w = (place - places[k - 1]) / (places[k] - places[k - 1])
    return (1.0 - w) * values[k - 1] + w * values[k]


def laws() -> tuple[FlowLaw, FlowLaw]:
    """The laws of the thesis (its Table 5-1; :func:`morphogen.laser.wang_phases`): that of the
    annealed steel, whose own test (sample 0 of :func:`force_curve`) is 0.99 to 1.03 times it from
    1 to 13 % of strain, and that of the martensite, from a sheet that is all martensite."""
    from morphogen.laser import wang_phases

    steel, martensite = wang_phases()
    return steel.law, martensite.law


def uniform_stress(law: FlowLaw, strain) -> np.ndarray:
    """The nominal stress (MPa) at the engineering ``strain`` of a sheet of one metal whose
    strain is uniform, beyond its yield stress."""
    from morphogen.laser import PlasticSheet

    p = np.linspace(0.0, 0.5, 5001)
    true = law.stress(p)
    strain = np.asarray(strain, dtype=float)
    return np.interp(np.log1p(strain), p + true / PlasticSheet(law).young, true) / (1.0 + strain)


def pulled(sample: int, *, width: float | None = None, strength: float = 1.0,
           offsets=(0.0,), track: FlowLaw | None = None, matrix: FlowLaw | None = None,
           window: float = WINDOW, max_strain: float = 0.1,
           element: float = 0.25) -> Pulled:  # fmt: skip
    """Pull a ``sample`` by finite elements (membrane, von Mises, large rotations;
    :func:`~morphogen.laser.identification.pattern_test`), two periods long or more, with a
    track of ``width`` (mm; that of the sample by default) whose flow stress is ``strength``
    times that of the law ``track``, beside a steel of the law ``matrix`` (by default the
    :func:`laws` of the thesis), at each of the ``offsets`` (mm, increasing) from the
    middle of the sheet. ``window``: the strain windows (mm) that blur the maps. A few seconds an
    offset, on elements of 0.25 mm; the straight track, strained as the sheet beside it, in
    closed form."""
    if sample not in SAMPLES:
        raise ValueError(f"pulled: one of {tuple(SAMPLES)}")
    from morphogen.laser import (
        PlasticSheet,
        Specimen,
        cells,
        pattern_test,
        track_labels,
    )

    sheet, offsets = SAMPLES[sample], tuple(float(v) for v in offsets)
    matrix, track = (given or law for given, law in zip((matrix, track), laws(), strict=True))
    if not offsets or list(offsets) != sorted(set(offsets)):
        raise ValueError("pulled: increasing offsets")
    track = replace(track, sigma0=strength * track.sigma0, a=strength * track.a)
    if sheet.period is None:
        strains, share = np.linspace(0.004, max_strain, 100), (width or sheet.width) / WIDTH
        stress = share * uniform_stress(track, strains)
        stress += (1.0 - share) * uniform_stress(matrix, strains)
        shape = (len(offsets), len(strains))
        strains, stress = np.broadcast_to(strains, shape), np.broadcast_to(stress, shape)
        return Pulled(sample, offsets, strains, stress, None)
    period = sheet.period
    length = max(30.0, 2.0 * period)
    strip = Specimen("strip", length, WIDTH, THICKNESS, clamped=False, element=element)
    edge = round(window / _SPACING)  # points beyond the period kept, for whole windows
    out = []
    for offset in offsets:
        path = cells.corrugation(strip, sheet.amplitude, sheet.period, resolution=256)
        labels = track_labels(
            [line + np.array([0.0, offset]) for line in path], width or sheet.width
        )
        test = pattern_test(strip, (PlasticSheet(matrix), PlasticSheet(track)), labels,
                            max_strain=max_strain, step=0.002, max_step=0.005)  # fmt: skip
        margin = 0.5 * (length - period) - edge * _SPACING
        seen = test.measured(_SPACING, window, inside=False, margin=margin)
        map_ = seen.gradients[:, :, 0, 0].reshape(len(test.force), -1, round(WIDTH / _SPACING))
        map_ = map_[:, edge:-edge] - 1.0
        # from the start of a period of the sine, the first at x = 0
        map_ = np.roll(map_, round((margin / _SPACING + edge) % (period / _SPACING)), axis=1)
        out.append((map_.mean(axis=(1, 2)), test.force / (WIDTH * THICKNESS), map_))
    steps = min(len(m) for *_, m in out)
    strains, stresses, maps = (np.stack([row[k][:steps] for row in out]) for k in range(3))
    return Pulled(sample, offsets, strains, stresses, maps)
