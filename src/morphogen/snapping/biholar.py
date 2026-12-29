"""The confined biholar sheet: a mechanical metamaterial whose response is programmed by a
squeeze (theory notes, §425).

A slab of rubber is pierced by a square array of holes of two alternating diameters. Pressed
from above it polarizes: its large holes flatten along x and its small ones along y, or the
other way round when it is squeezed from the sides. A lateral squeeze held at a given value
sets the two against each other: as it grows, the response to the vertical compression
passes from (i) monotonic to (ii) non-monotonic, (iii) hysteretic, and (iv) monotonic in the
polarization of the squeeze (Florijn, Coulais & van Hecke 2014 and 2016).

:class:`Biholar` is the geometry, by its diameters or by the two numbers of the authors, the
thickness ``t`` of the ligaments over the pitch and the difference ``chi`` of the diameters
over the pitch. :class:`ConfinedBiholar` is the sheet between its plates and its clamps, with
the quantities of the authors: the strains ``ε_x`` and ``ε_y``, the scaled stress ``S`` and the
polarization ``Ω`` of the central hole. Its two protocols are those of the paper:
:meth:`ConfinedBiholar.compress` squeezes, then presses;
:meth:`ConfinedBiholar.decompress` presses, then squeezes, and releases the press: it finds
the branches that the first does not reach. :func:`transitions` places the limits between the
regimes; :func:`design_loop` chooses the holes and the squeeze that dissipate a given energy
per cycle and keep it best when the ligaments come out thinner or thicker than drawn.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from morphogen.snapping.loading import Control, Loading, SheetPath, SnapError, State
from morphogen.snapping.reading import Reading, read_path
from morphogen.snapping.sheet import Rod, Rubber, SoftSheet

__all__ = [
    "Biholar",
    "ConfinedBiholar",
    "LoopDesign",
    "Response",
    "Transitions",
    "design_loop",
    "transitions",
]


@dataclass(frozen=True)
class Biholar:
    """A sheet with ``rows x columns`` whole holes at the ``pitch`` (mm), of diameters
    ``large`` and ``small`` (mm) in turn, the central one large, cut on each side through
    the centres of one more column; ``below`` and ``above``: the distances (mm) from the
    centres of the lowest and highest rows to the ends of the sheet."""

    pitch: float = 10.0
    large: float = 9.5
    small: float = 7.5
    rows: int = 5
    columns: int = 5
    below: float = 7.0
    above: float = 7.0

    def __post_init__(self) -> None:
        if not 0.0 < self.small <= self.large:
            raise ValueError("biholar: 0 < small <= large")
        if self.ligament <= 0.0 or self.large >= math.sqrt(2.0) * self.pitch:
            raise ValueError("biholar: the holes overlap")
        if self.rows < 1 or self.columns < 1 or self.rows % 2 == 0 or self.columns % 2 == 0:
            raise ValueError("biholar: odd numbers of rows and of columns (a central hole)")
        if min(self.below, self.above) <= 0.5 * self.large:
            raise ValueError("biholar: the ends of the sheet cut its holes")

    @staticmethod
    def of(t: float, chi: float, pitch: float = 10.0, **others) -> Biholar:
        """The sheet of ligaments ``t`` and of difference of diameters ``chi``, both over the
        pitch: ``D1, D2 = pitch (1 - t ± chi / 2)``."""
        return Biholar(pitch, pitch * (1.0 - t + 0.5 * chi), pitch * (1.0 - t - 0.5 * chi),
                       **others)  # fmt: skip

    @property
    def ligament(self) -> float:
        """The thickness of the ligaments (mm), ``t'`` of the authors."""
        return self.pitch - 0.5 * (self.large + self.small)

    @property
    def t(self) -> float:
        """The thickness of the ligaments over the pitch."""
        return self.ligament / self.pitch

    @property
    def chi(self) -> float:
        """The difference of the diameters over the pitch."""
        return (self.large - self.small) / self.pitch

    @property
    def width(self) -> float:
        """The width of the sheet (mm), from centre to centre of its side holes."""
        return (self.columns + 1) * self.pitch

    @property
    def height(self) -> float:
        """The height of the sheet (mm)."""
        return (self.rows - 1) * self.pitch + self.below + self.above

    @property
    def span(self) -> float:
        """The distance (mm) between the clamps at rest, in the large side holes."""
        return self.width - self.large

    def with_ligament(self, change: float) -> Biholar:
        """The sheet whose holes are ``change`` mm smaller, its ligaments thicker by so
        much (a tolerance of the mould)."""
        return replace(self, large=self.large - change, small=self.small - change)

    def diameter(self, row: int, column: int) -> float:
        """The diameter of a hole (``column`` 0 and ``columns + 1``: the side holes)."""
        even = (row - (self.rows - 1) // 2 + column - (self.columns + 1) // 2) % 2 == 0
        return self.large if even else self.small

    def holes(self) -> list[tuple[int, int, float, float, float]]:
        """The holes ``(row, column, x, y, diameter)``, those of the sides among them."""
        return [
            (i, j, j * self.pitch, self.below + i * self.pitch, self.diameter(i, j))
            for i in range(self.rows)
            for j in range(self.columns + 2)
        ]

    def clamped_rows(self) -> list[int]:
        """The rows whose side holes are large: those that the clamps hold."""
        return [i for i in range(self.rows) if self.diameter(i, 0) == self.large]

    def circles(self) -> list[tuple[float, float, float]]:
        """The circles ``(x, y, radius)`` of the holes."""
        return [(x, y, 0.5 * d) for _, _, x, y, d in self.holes()]

    def mesh(self, h: float = 1.0, across: float = 1.5, *, arc: float = 0.0, fine: float = 0.3,
             far: float = 2.0):  # fmt: skip
        """The triangles of the sheet
        (:func:`~morphogen.kirigami.mesh.mesh_sheet`): the edges of the holes cut at ``h`` mm
        and finer in the ligaments, ``across`` segments over their thickness; at the clamps,
        arcs of length ``arc`` (mm; 0: none) cut at ``fine``; ``far`` from the holes."""
        from morphogen.kirigami.mesh import mesh_sheet

        full = 2.0 * math.pi
        t = np.linspace(0.0, full, 2881)
        parts = []
        for i, j, x, y, d in self.holes():
            r = 0.5 * d
            marks, face = [0.5 * k * math.pi for k in range(4)], None
            if arc and j in (0, self.columns + 1) and i in self.clamped_rows():
                face = 0.0 if j == 0 else math.pi
                marks += [face - 0.5 * arc / r, face + 0.5 * arc / r]
            gap = np.full(len(t), np.inf)  # the thickness of the material facing the edge
            for k, (a, b) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
                cx = self.pitch * math.cos(0.5 * k * math.pi)
                cy = self.pitch * math.sin(0.5 * k * math.pi)
                facing = np.hypot(r * np.cos(t) - cx, r * np.sin(t) - cy)
                gap = np.minimum(gap, facing - 0.5 * self.diameter(i + a, j + b))
            size = np.clip(gap / across, 0.02 * d, h)
            if face is not None:
                off = np.abs((t - face + math.pi) % full - math.pi) * r
                size = np.minimum(size, fine + 0.3 * np.maximum(off - 0.5 * arc, 0.0))
            marks = np.unique(np.round(np.array(marks) % full, 12))
            rate = 1.0 / size
            count = np.concatenate(
                [[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * r * np.diff(t))]
            )
            points = []
            for a, b in zip(marks, np.append(marks[1:], marks[0] + full), strict=True):
                ca, cb = np.interp([a, b], t, count)
                # (the mesh halves the segments a little longer than the size asked for)
                n = max(1, math.ceil((cb - ca) / 1.96))
                points += [a, *np.interp(ca + (cb - ca) * np.arange(1, n) / n, count, t)]
            at = ";".join(
                f"{x - 0.5 * self.width + r * math.cos(a):.12f},"
                f"{y - 0.5 * self.height + r * math.sin(a):.12f}"
                for a in points
            )
            parts.append(f"X({at})")
        return mesh_sheet(";".join(parts), self.width, self.height, h_cut=h, h_far=far)


@dataclass(frozen=True, eq=False)
class Response:
    """The response of a confined sheet at the squeeze ``squeeze`` (``ε_x``): along the path,
    the vertical ``strain`` ``ε_y``, the scaled ``stress`` ``S`` and the ``polarization`` ``Ω``
    of the central hole; the :class:`~morphogen.snapping.reading.Reading` ``reading`` of the
    ``path`` and the ``regime`` of the authors, ``"i"`` to ``"iv"``, read on the curve: between
    (iii) and (iv) a part of the sheet may snap alone, ``"iii"`` with a small loop, when
    ``polarization`` keeps its sign; ``loop``: the area of the loop of a cycle in
    ``(ε_y, S)``."""

    squeeze: float
    strain: np.ndarray
    stress: np.ndarray
    polarization: np.ndarray
    regime: str
    loop: float
    reading: Reading
    path: SheetPath = field(repr=False)

    @property
    def fall(self) -> float:
        """The fall of the stress from its first maximum to the minimum after it (0 for a
        monotonic response), ``ΔS`` of the authors."""
        e = self.reading.extrema
        return 0.0 if len(e) < 2 else (e[0][1] - e[1][1]) * self._scale

    @property
    def width(self) -> float:
        """The difference of strain between that minimum and that maximum, ``ε^w``."""
        e = self.reading.extrema
        share = np.ptp(self.strain) / np.ptp(self.path.q)
        return 0.0 if len(e) < 2 else float((e[1][0] - e[0][0]) * share)

    @property
    def _scale(self) -> float:
        k = int(np.argmax(np.abs(self.path.force)))
        return float(self.stress[k] / self.path.force[k])

    def rows(self) -> list[dict]:
        """The curve as rows, for a table."""
        return [
            {"strain": float(e), "stress": float(s), "polarization": float(w),
             "stable": bool(k == 0)}
            for e, s, w, k in zip(self.strain, self.stress, self.polarization, self.path.held,
                                  strict=True)
        ]  # fmt: skip


class ConfinedBiholar:
    """A biholar sheet glued on two plates, one that moves down, and squeezed at the sides of
    its rows of large side holes (see the module).

    ``hold``: how the clamps act. ``"arcs"``: an arc of ``arc`` mm of each side hole moves
    along x with its clamp, free along y (the simulations of Florijn et al. 2016);
    ``"rods"``: a rigid rod of diameter ``rod`` mm presses on each side hole without friction,
    free along y (Dal & Göktepe 2027); ``"glued"``: the same rods, glued. ``rubber``: a
    :class:`~morphogen.snapping.sheet.Rubber`, a thick slab whose faces are free by default;
    ``plates``: ``"held"`` at their distance at rest during the squeeze (Florijn et al.), or
    ``"free"`` to follow the sheet under no force (they come closer: its pattern is auxetic),
    the vertical strain then counted from the distance that they take (Dal & Göktepe).
    ``touch``: the contact between the edges of the holes. The mesh: :meth:`Biholar.mesh`."""

    def __init__(self, biholar: Biholar | None = None, rubber: Rubber | None = None, *,
                 hold: str = "arcs", arc: float = 1.1, rod: float = 1.2, plates: str = "held",
                 touch=True, h: float = 1.0, across: float = 1.5,
                 split: bool | None = None):  # fmt: skip
        if hold not in ("arcs", "rods", "glued"):
            raise ValueError("hold: arcs, rods or glued")
        if plates not in ("held", "free"):
            raise ValueError("plates: held or free")
        self._free = ("press",) if plates == "free" else ()
        self.biholar = b = Biholar() if biholar is None else biholar
        self.rubber = rubber = Rubber(plane="generalized") if rubber is None else rubber
        self.hold = hold
        rows = b.clamped_rows()
        if not rows:
            raise ValueError("no row of large side holes to hold: one column more or less")
        middles = [b.below + i * b.pitch for i in rows]
        rods = []
        if hold != "arcs":
            skin = min(0.05, 0.1 * rod)
            for x, way in ((0.0, 1.0), (b.width, -1.0)):
                at = x + way * (0.5 * b.large - 0.5 * rod)
                # rods that no friction holds are kept from drifting by a very weak spring
                glued = 1e2 * rubber.young if hold == "glued" else 1e-5 * rubber.young
                rods += [Rod((at, y), rod, skin, 400.0 * rubber.young, glued) for y in middles]
        mesh = b.mesh(h, across, arc=arc if hold == "arcs" else rod)
        self.sheet = s = SoftSheet(mesh, rubber, circles=b.circles(), rods=rods, touch=touch,
                                   split=split)  # fmt: skip
        if hold == "arcs":
            clamps = None
            for x, way in ((0.0, 1.0), (b.width, -1.0)):
                for y in middles:
                    held = s.nodes(self._on_arc(x, y, way, 0.5 * b.large, arc))
                    more = Control.along(s, held, (way, 0.0))
                    clamps = more if clamps is None else clamps + more
        else:
            n = len(middles)
            clamps = Control(np.array([s.rod_dofs(k)[0] for k in range(2 * n)]),
                             np.array([1.0] * n + [-1.0] * n))  # fmt: skip
        bottom, top = s.bottom(), s.top()
        fixed = np.concatenate([bottom, s.n + bottom, top])
        controls = {"press": Control.along(s, top, (0.0, -1.0)), "squeeze": clamps}
        self.loading = Loading(s, controls, fixed=fixed)
        # rods that nothing presses yet are held along y until they bear on the holes
        self._first = self.loading
        if hold == "rods":
            along = [s.rod_dofs(k)[1] for k in range(len(rods))]
            self._first = Loading(s, controls, fixed=np.concatenate([fixed, along]))
        row, column = (b.rows - 1) // 2, (b.columns + 1) // 2
        self._centre = s.ring_at(column * b.pitch, b.below + row * b.pitch)
        self._squeezed: dict[float, State] = {0.0: self.loading.start()}

    @staticmethod
    def _on_arc(x, y, way, radius, arc):
        def where(px, py):
            on = np.abs(np.hypot(px - x, py - y) - radius) < 1e-6
            return on & (np.abs(np.arctan2(py - y, way * (px - x))) * radius <= 0.5 * arc + 1e-6)

        return where

    # -- the quantities of the authors -------------------------------------------------------

    def push(self, squeeze: float) -> float:
        """The displacement (mm) of each side for the lateral strain ``squeeze`` (``ε_x``):
        half of it over the distance between the clamps at rest."""
        return 0.5 * float(squeeze) * self.biholar.span

    @property
    def travel(self) -> float:
        """The length (mm) over which the vertical strain ``ε_y`` counts the displacement of
        the upper plate: ``rows x pitch``."""
        return self.biholar.rows * self.biholar.pitch

    def stress(self, force):
        """The scaled stress ``S = 6 t' F / (E d (L + 2 t')²)`` of a force (N) on the sheet of
        thickness ``d``, ``L`` the distance between the clamps at rest: about the strain that
        would give this force to a beam of the thickness of the ligaments."""
        b, r = self.biholar, self.rubber
        across = b.span + 2.0 * b.ligament
        return 6.0 * b.ligament * np.asarray(force) / (r.young * r.thickness * across**2)

    def polarization(self, state: State) -> float:
        """The polarization ``Ω = (1 - p2 / p1) cos 2φ`` of the central hole, of axes ``p1 >=
        p2``, the longer at the angle ``φ`` from x: positive when it is flattened by the
        press, negative by the squeeze."""
        long, short, angle = self.sheet.ellipse(state.u, self._centre)
        return (1.0 - short / long) * math.cos(2.0 * angle)

    # -- the protocols -----------------------------------------------------------------------

    def squeezed(self, squeeze: float, *, step: float = 0.02) -> State:
        """The sheet squeezed at ``ε_x = squeeze``, the plates held or free, by steps of
        ``step``; from the nearest squeeze already reached."""
        key = round(float(squeeze), 12)
        if key not in self._squeezed:
            if len(self._squeezed) == 1 and self._first is not self.loading:
                small = min(key, 0.004)
                path = self._first.drive(self._squeezed[0.0], "squeeze", self.push(small), steps=2,
                                         free=self._free)  # fmt: skip
                self._squeezed[small] = path.last
                if small == key:
                    return path.last
            near = min((k for k in self._squeezed if k > 0.0 or self.hold != "rods"),
                       key=lambda k: abs(k - key))  # fmt: skip
            steps = max(1, math.ceil(abs(key - near) / step))
            path = self.loading.drive(self._squeezed[near], "squeeze", self.push(key), steps=steps,
                                      free=self._free)  # fmt: skip
            self._squeezed[key] = path.last
        return self._squeezed[key]

    def compress(self, squeeze: float, to: float = 0.045, *, step: float = 0.002,
                 longest: float = 0.006) -> Response:  # fmt: skip
        """Squeeze, then press down to the strain ``to`` (``ε_y``), following the path
        through its folds: the first step ``step``, the longest ``longest`` (in strain)."""
        start = self.squeezed(squeeze)
        zero = start.values["press"]
        path = self.loading.follow(start, "press",
                                   (zero - 0.02 * self.travel, zero + to * self.travel),
                                   step=step * self.travel,
                                   longest=longest * self.travel)  # fmt: skip
        return self.response(squeeze, path)

    def decompress(self, squeeze: float, start: float = 0.045, to: float = 0.0, *,
                   step: float = 0.002, longest: float = 0.006) -> Response:  # fmt: skip
        """Press to the strain ``start``, squeeze there, then release the press to the strain
        ``to``, following the path through its folds: the branch that :meth:`compress` may
        not reach."""
        top = self.loading.drive(self.loading.start(), "press", start * self.travel, steps=8,
                                 jump=True).last  # fmt: skip
        held = self.loading.drive(top, "squeeze", self.push(squeeze),
                                  steps=max(1, math.ceil(squeeze / 0.02)),
                                  jump=True).last  # fmt: skip
        zero = self.squeezed(squeeze).values["press"] if self._free else 0.0
        path = self.loading.follow(held, "press",
                                   (zero + to * self.travel, 1.001 * start * self.travel),
                                   step=step * self.travel, longest=longest * self.travel,
                                   sense=-1.0)  # fmt: skip
        return self.response(squeeze, path)

    def response(self, squeeze: float, path: SheetPath) -> Response:
        """A path of the press read with the quantities of the authors."""
        reading = read_path(path)
        turned = np.array([self.polarization(s) for s in path.states])
        regime = {"monotonic": "i", "snap-through": "ii", "snap-back": "iii"}[reading.regime]
        if regime == "i" and (turned[-1] - turned[0]) * (path.q[-1] - path.q[0]) < 0.0:
            regime = "iv"  # pressed, the sheet keeps the polarization of the squeeze
        loop = float(self.stress(reading.loop) / self.travel)
        zero = self.squeezed(squeeze).values["press"] if self._free else 0.0
        strain = (path.q - zero) / self.travel
        return Response(float(squeeze), strain, self.stress(path.force), turned, regime, loop,
                        reading, path)  # fmt: skip


# -- the limits between the regimes ----------------------------------------------------------


@dataclass(frozen=True)
class Transitions:
    """The limits between the regimes of a sheet, by its squeeze ``ε_x``: ``falls``, from
    which the stress falls on a stretch of the path ((i)-(ii)); ``turns``, from which the path
    turns back and a cycle dissipates ((ii)-(iii)); ``strain``: the vertical strain where the
    stress starts to fall, at ``falls``; ``responses``: those computed on the way."""

    falls: float
    turns: float
    strain: float
    responses: list = field(default_factory=list, repr=False)


def _lowest(response: Response, quantity: str) -> tuple[float, float]:
    """The lowest slope of the path ``dF/ds`` or ``dq/ds`` (``s`` the arc length), over its
    mean, and the strain where it is."""
    from scipy.interpolate import CubicHermiteSpline

    p = response.path
    s, keep = np.unique(p.arc, return_index=True)
    rate = CubicHermiteSpline(
        s, getattr(p, quantity)[keep], getattr(p, "d" + quantity)[keep]).derivative()  # fmt: skip
    fine = np.linspace(s[0], s[-1], 2001)[20:-20]
    k = int(np.argmin(rate(fine)))
    span = np.ptp(p.q) if quantity == "q" else np.ptp(p.force)
    at = float(np.interp(fine[k], s, response.strain[keep]))
    return float(rate(fine[k])) * (s[-1] - s[0]) / span, at


def transitions(sheet: ConfinedBiholar, low: float, high: float, *, to: float = 0.045,
                tol: float = 5e-4) -> Transitions:  # fmt: skip
    """The limits between the regimes of ``sheet`` between two squeezes ``low`` (a monotonic
    response) and ``high`` (a hysteretic one, or past the hysteresis, where the sheet keeps the
    pattern of its squeeze: weaker squeezes are then tried in turn), to within ``tol``: where
    the lowest slopes of the force and of the displacement along the path vanish (Brent's
    method)."""
    from scipy.optimize import brentq

    known: dict[float, Response] = {}

    def slope(squeeze, quantity):
        if squeeze not in known:
            known[squeeze] = sheet.compress(squeeze, to)
        return _lowest(known[squeeze], quantity)

    if slope(low, "force")[0] <= 0.0:
        raise ValueError(f"transitions: the response is not monotonic at {low:g}")
    tried = np.linspace(high, low, 9)[:-1]
    high = next((float(k) for k in tried if slope(float(k), "q")[0] < 0.0), None)
    if high is None:
        raise ValueError(f"transitions: no hysteretic response from {low:g} to {tried[0]:g}")
    found = {}
    for quantity in ("force", "q"):
        a, b = low, high
        # the tightest bracket among the squeezes computed, those past the hysteresis left out
        for k in [low, high, *(k for k in known if k < high)]:
            a, b = (max(a, k), b) if slope(k, quantity)[0] > 0.0 else (a, min(b, k))
        found[quantity] = float(brentq(lambda k, name=quantity: slope(k, name)[0], a, b, xtol=tol))
    near = min(known, key=lambda k: abs(k - found["force"]))
    strain = slope(near, "force")[1]
    return Transitions(found["force"], found["q"], strain, [known[k] for k in sorted(known)])


# -- the design ------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopDesign:
    """A sheet designed to dissipate a given energy per cycle: its ``biholar`` geometry, the
    ``squeeze`` (``ε_x``) that gives the energy ``loop`` (mJ, for the thickness of the rubber),
    the energies ``thin`` and ``thick`` with ligaments thinner and thicker by the tolerance at
    the same squeeze, the largest relative ``error`` of the two, and ``tried``: the other
    candidates, as ``(biholar, squeeze or None, error)``."""

    biholar: Biholar
    squeeze: float
    loop: float
    thin: float
    thick: float
    error: float
    tried: list = field(default_factory=list, repr=False)


def _loop(sheet: ConfinedBiholar, squeeze: float, to: float) -> float:
    """The energy (mJ) of the loop of a cycle to the strain ``to``; infinite when the press
    has not turned the pattern of the squeeze into its own by then: too strong a squeeze,
    even if a part of the sheet snaps on the way (a small loop, not that of the pattern)."""
    r = sheet.compress(squeeze, to)
    if r.regime == "iv" or not r.reading.closed or r.polarization[0] * r.polarization[-1] > 0.0:
        return math.inf
    return r.reading.loop


def design_loop(target: float, candidates: Sequence[Biholar], rubber: Rubber | None = None, *,
                tolerance: float = 0.05, bracket: tuple[float, float] = (0.05, 0.25),
                to: float = 0.06, tol: float = 0.02, **options) -> LoopDesign:  # fmt: skip
    """Choose among ``candidates`` the sheet that dissipates ``target`` mJ per cycle under an
    imposed displacement (for the thickness of ``rubber``) and keeps it best when its
    ligaments come out ``tolerance`` mm thinner or thicker, as they do from a mould: for
    each, the squeeze (in ``bracket``) whose loop is ``target`` to within the share ``tol``,
    by bisection on the square root of the loop, then the loops of the two altered sheets at
    that squeeze. ``to``: the strain at the end of the cycle; ``options``: those of
    :class:`ConfinedBiholar`."""
    if target <= 0.0:
        raise ValueError("design_loop: a positive energy")
    best, tried = None, []
    for geometry in candidates:
        sheet = ConfinedBiholar(geometry, rubber, **options)
        (a, b), fa, fb = bracket, 0.0, math.inf
        squeeze, loop = None, math.nan
        for _ in range(24):
            if math.isfinite(fb):  # the loop starts from zero as a power of the squeeze
                ra, rb, rc = (v ** (2.0 / 3.0) for v in (fa, fb, target))
                c = a + (b - a) * min(0.8, max(0.2, (rc - ra) / (rb - ra)))
            else:
                c = 0.5 * (a + b)
            try:
                value = _loop(sheet, c, to)
            except SnapError:
                value = math.inf
            if abs(value - target) <= tol * target:
                squeeze, loop = c, value
                break
            a, b, fa, fb = (c, b, value, fb) if value < target else (a, c, fa, value)
            if b - a < 1e-5:
                break
        if squeeze is None:
            tried.append((geometry, None, math.inf))
            continue
        altered = []
        for change in (-tolerance, tolerance):
            other = ConfinedBiholar(geometry.with_ligament(change), rubber, **options)
            # the clamps close by the same displacement, whatever the holes
            same = 2.0 * sheet.push(squeeze) / other.biholar.span
            altered.append(_loop(other, same, to))
        error = max(abs(v - target) for v in altered) / target
        tried.append((geometry, squeeze, error))
        if best is None or error < best.error:
            best = LoopDesign(geometry, squeeze, loop, *altered, error, tried)
    if best is None:
        raise ValueError(f"design_loop: no candidate dissipates {target:g} mJ in the bracket")
    return best
