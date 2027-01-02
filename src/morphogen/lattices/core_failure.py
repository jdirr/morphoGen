"""Which failure comes first in a core of thin walls: its mechanisms and their maps over two
sizes, such as the thickness of the walls and the diameter of their holes (theory notes, §487).

*Mechanisms.* Each is the mean stress of the core at which it starts:

* ``buckling``: the walls leave their planes. They carry more beyond it, but lose stiffness;
* ``matrix cracks``: a first crack along the fibres of a ply;
* ``fibres break``: the fibres of a ply, at the worst point or at a distance from the holes
  (:mod:`morphogen.laminates.holes`);
* ``yield``, ``fracture`` or ``crushing``: those of walls of metals, ceramics or foams;
* ``collapse``: the walls give way, in the closed forms: at the break of the straight walls, or
  after buckling at ``sqrt(σ_buckling σ_break)``, von Kármán's effective width.

*From the shells.* :func:`core_mechanisms` reads them in a :class:`~morphogen.lattices.cores.
WallCell`: in its linear state, walls straight, a few tenths of a second for a core; or along its
path beyond buckling, where the bent walls fail sooner, a few seconds. Walls that buckle in shear
need some 14 elements across them for 5 %, in compression 7 for 7 %.

*In closed form.* :func:`honeycomb_mechanisms` for a honeycomb of ribbons, in a few tenths of a
second, and milliseconds for each other diameter of the holes: the walls as panels clamped in the
faces and supported along their joints, the shear flows that balance at the joints, the strength
of the laminate with its hole by Whitney and Nuismer.

*Maps.* :func:`failure_map` computes the mechanisms over two sizes; a :class:`FailureMap` tells
which is first where, at which stress, and where two of them are equal, the corner of a design
that no longer gains from one alone."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from morphogen.homogenization.panels import panel_buckling
from morphogen.laminates.holes import HoledPlate, orthotropic_concentration, width_factor
from morphogen.lattices.cores import WallCell, _vector

__all__ = [
    "FailureMap",
    "core_mechanisms",
    "failure_map",
    "honeycomb_mechanisms",
]

#: The mechanisms of the plies, and the words of the modes of their criteria
PLY_MECHANISMS = {
    "matrix cracks": ("matrix", "shear"),
    "fibres break": ("fibre",),
    "yield": ("yield",),
    "fracture": ("fracture",),
    "crushing": ("crushing",),
}
#: The colours of the mechanisms in the maps, always the same for each
COLORS = {
    "buckling": "#257de0",
    "matrix cracks": "#f47230",
    "fibres break": "#00b894",
    "collapse": "#f2a600",
    "yield": "#ee7fac",
    "fracture": "#008a17",
    "crushing": "#6a4ce2",
}


def core_mechanisms(cell: WallCell, strain, *, free=(), criterion: str | None = None,
                    away: float = 0.0, beyond: int = 0,
                    reach: float = 2.0) -> dict[str, float]:  # fmt: skip
    """The mean stress of a core, along the largest component of ``strain`` (see
    :meth:`~morphogen.lattices.cores.WallCell.state`; only its direction counts), at which each
    mechanism starts (see the module), in absolute value; those that do not occur left out.
    ``criterion`` and ``away``: see :meth:`~morphogen.lattices.cores.CorePath.first_failure`.
    ``beyond``: the steps of the path followed beyond buckling (0: the walls stay straight), up
    to ``reach`` times the strain of the last failure of the straight walls: buckling relieves
    the middle of the walls and their holes, whose fibres may break at twice that strain. A
    failure that the buckled walls do not reach by then is left out."""
    c = int(np.argmax(np.abs(_vector(strain))))
    state = cell.state(strain, free)
    b = cell.buckling(strain, 1, free=free)
    critical = float(b.factors[0]) if len(b.factors) else math.inf
    out = {"buckling": abs(float(critical * state.stress[c]))} if critical < math.inf else {}
    straight = {}
    for name, words in PLY_MECHANISMS.items():
        first = state.first_failure(words, criterion=criterion, away=away)
        if first.factor < math.inf:
            straight[name] = first
    out |= {name: abs(float(f.stress[c])) for name, f in straight.items()}
    last = max((f.factor for f in straight.values()), default=0.0)
    if beyond and last > critical:
        steps = np.linspace(0.0, 1.0, int(beyond) + 1)[1:]
        path = cell.path(reach * last * _vector(strain), steps, free=free)
        for name in straight:
            bent = path.first_failure(PLY_MECHANISMS[name], criterion=criterion, away=away)
            if bent.factor < math.inf:
                out[name] = abs(float(bent.stress[c]))
            else:  # the buckled core never carries the stress of the straight walls
                del out[name]
    return out


def honeycomb_mechanisms(cell_size: float, height: float, laminate, component: str = "33", *,
                         ribbon=None, cell_angle: float = 30.0, length_ratio: float = 1.0,
                         hole: float = 0.0, distance: float = 0.0, method: str = "point",
                         criterion: str | None = None, edges: str = "CSCS",
                         strength: float | None = None) -> dict[str, float]:  # fmt: skip
    """The mechanisms of a honeycomb of ribbons (the sizes of
    :func:`~morphogen.lattices.cores.honeycomb_core`; the inclined walls of ``laminate``, its
    angles from the axis of the cells; ``ribbon``: the laminate of the walls along the ribbons,
    None: two sheets glued) in closed form, as the mean stress of the core in compression along
    its cells (``"33"``) or in transverse shear along the ribbons (``"23"``) or across them
    (``"31"``).

    The walls buckle as panels whose ``edges`` are ``CSCS``: clamped in the faces, supported along
    the joints; they are free to widen as they shorten (the joints hold some of it back in the
    shells of :func:`core_mechanisms`) and their shear flows are uniform (the faces make them
    uneven); their buckling does not see the holes, which lower it where they are large (§487).
    ``hole``: the diameter of a hole in the inclined walls, whose stress counts at the
    characteristic ``distance`` (``method``: see :class:`~morphogen.laminates.holes.
    HoledPlate`). ``strength``: that of a wall without holes, over its thickness, as tested
    (compression or shear); None: the first break of the fibres of its plies."""
    from morphogen.laminates.clt import Laminate

    if component not in ("33", "23", "31"):
        raise ValueError('component: "33", "23" or "31"')
    angle = math.radians(cell_angle)
    w = float(cell_size)
    length = 0.5 * w / math.cos(angle)
    rise, b = length * math.sin(angle), length_ratio * length
    area = w * (b + rise)
    double = Laminate([*laminate.layers, *laminate.layers]) if ribbon is None else ribbon
    walls = [(laminate, length, 2, hole), (double, b, 1, 0.0)]  # its length, how many, its hole
    # the resultants of each wall for a unit stress of the core
    if component == "33":  # the same shortening for all, each free to widen
        stiff = [1.0 / np.linalg.inv(lam.A)[0, 0] for lam, *_ in walls]
        carried = sum(k * size * n for k, (_, size, n, _) in zip(stiff, walls, strict=True))
        loads = [np.array([-k * area / carried, 0.0, 0.0]) for k in stiff]
    elif component == "23":  # the flow of a ribbon parts into its two inclined walls
        loads = [np.array([0.0, 0.0, q * w]) for q in (0.5, 1.0)]
    else:
        loads = [np.array([0.0, 0.0, b + rise]), np.zeros(3)]
    found: dict[str, list[float]] = {}
    for (lam, size, _, d), load in zip(walls, loads, strict=True):
        if not np.any(load):
            continue
        most = float(np.abs(load).max())
        key = (lam.abd.tobytes(), lam.shear_stiffness.tobytes(), lam.thickness)
        factor = _panel(*key, (float(height), size), edges, tuple((load / most).tolist())) / most
        found.setdefault("buckling", []).append(factor)
        plate, narrow = HoledPlate(lam, d) if d > 0 else None, 1.0
        if plate is not None and component == "33":  # the wall is a strip of finite width
            s = plate.compliance
            k = orthotropic_concentration(1 / s[0, 0], 1 / s[1, 1], 1 / s[2, 2],
                                          -s[0, 1] / s[0, 0])  # fmt: skip
            narrow = width_factor(d / size, k)
        for name, words in PLY_MECHANISMS.items():
            if plate is not None:
                first = plate.ply_failure(load, distance, criterion=criterion, modes=words)
                factor = first.load_factor * narrow
            else:
                factor = _plain_failure(lam, load, criterion, words)
            if name == "fibres break" and strength is not None:
                factor = float(strength) * lam.thickness / float(np.abs(load).max())
                if plate is not None:
                    factor *= narrow / _peak(lam, load, d, distance, method)
            if factor < math.inf:
                found.setdefault(name, []).append(factor)
    out = {name: min(v) for name, v in found.items()}
    breaks = [v for k, v in out.items() if k not in ("buckling", "matrix cracks")]
    if breaks:
        ends = min(breaks)
        out["collapse"] = math.sqrt(out["buckling"] * ends) if out["buckling"] < ends else ends
    return out


@lru_cache(maxsize=1024)
def _panel(abd: bytes, shear: bytes, thickness: float, size, edges: str, load) -> float:
    """The critical factor of a wall as a panel: kept, as a map over the holes asks for it
    again."""
    f = np.frombuffer(shear).reshape(2, 2)
    k = np.frombuffer(abd).reshape(6, 6)
    plate = {"A": k[:3, :3], "B": k[:3, 3:], "D": k[3:, 3:], "tensor": k, "thickness": thickness,
             "shear_stiffness": f}  # fmt: skip
    return float(panel_buckling(plate, size, edges, load, modes=1).values[0])


def _plain_failure(lam, load, criterion, words) -> float:
    """The factor of a uniform membrane load at which the plies first fail by some modes, the
    wall held flat."""
    from morphogen.laminates.failure import mode_ratios

    strain = np.linalg.inv(lam.A) @ load
    best = math.inf
    for j, layer in enumerate(lam.layers):
        stress = (lam._rotations[0][j] @ lam._qstack[j] @ strain)[None]
        for mode, ratio in mode_ratios(layer.ply, stress, criterion).items():
            if any(word in mode for word in words):
                best = min(best, float(ratio[0]))
    return best


def _peak(lam, load, diameter: float, distance: float, method: str) -> float:
    """The stress beside a hole over that of a wall, under a pull or a shear (the shear as two
    equal and opposite pulls at 45 degrees)."""
    if load[0]:
        return HoledPlate(lam, diameter).peak(distance, method)
    plate = HoledPlate(lam, diameter)
    angles = np.linspace(0.0, 180.0, 181)
    n = plate.resultants(plate.curve(angles, distance), load / np.abs(load[2]))
    r = np.hypot(0.5 * (n[:, 0] - n[:, 1]), n[:, 2])
    return float(np.max(np.abs(0.5 * (n[:, 0] + n[:, 1])) + r))


# -- maps --------------------------------------------------------------------------------------


@dataclass
class FailureMap:
    """The mechanisms of a core over two sizes: the values ``x`` and ``y``, their ``names``, and
    the ``stresses`` at which each mechanism starts (y by x; ``inf`` where it does not)."""

    x: np.ndarray
    y: np.ndarray
    stresses: dict[str, np.ndarray] = field(repr=False)
    names: tuple[str, str] = ("x", "y")

    def _stack(self, among=None) -> tuple[list[str], np.ndarray]:
        names = list(self.stresses) if among is None else list(among)
        unknown = set(names) - set(self.stresses)
        if unknown or not names:
            raise ValueError(f"mechanisms: some of {', '.join(self.stresses)}")
        return names, np.stack([self.stresses[n] for n in names])

    def first(self, among=None) -> np.ndarray:
        """The name of the first mechanism at each point, ``among`` some of them (None: all;
        empty where none occurs)."""
        names, every = self._stack(among)
        out = np.array(names, dtype=object)[np.argmin(every, axis=0)]
        out[~np.isfinite(every.min(axis=0))] = ""
        return out

    def stress(self, among=None) -> np.ndarray:
        """The stress at which the first mechanism starts at each point."""
        return self._stack(among)[1].min(axis=0)

    def shares(self, among=None) -> dict[str, float]:
        """The share of the points of the map where each mechanism is first."""
        first = self.first(among)
        return {n: float(np.mean(first == n)) for n in self._stack(among)[0]}

    def boundary(self, one: str, other: str) -> np.ndarray:
        """Where two mechanisms start together: for each ``x``, the ``y`` between two values of
        the map where the ratio of their stresses crosses 1 (the first crossing, by
        interpolation of its logarithm; NaN without one)."""
        a, b = self._stack((one, other))[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.log(a) - np.log(b)
        out = np.full(len(self.x), np.nan)
        for i in range(len(self.x)):
            column = r[:, i]
            cross = np.flatnonzero(np.isfinite(column[:-1]) & np.isfinite(column[1:])
                                   & (column[:-1] * column[1:] <= 0))  # fmt: skip
            if len(cross):
                j = int(cross[0])
                span = column[j] - column[j + 1]
                share = column[j] / span if span else 0.0
                out[i] = self.y[j] + share * (self.y[j + 1] - self.y[j])
        return out

    def rows(self) -> list[dict]:
        """One row per point: its two sizes, its first mechanism, the stress of each."""
        first = self.first()
        return [
            {self.names[0]: float(x), self.names[1]: float(y), "first": str(first[j, i]),
             **{n: float(s[j, i]) for n, s in self.stresses.items()}}
            for j, y in enumerate(self.y) for i, x in enumerate(self.x)
        ]  # fmt: skip

    def plot(self, ax=None, *, among=None, levels=None, unit: str = ""):
        """Draw the map (matplotlib, without pyplot): the field of each first mechanism, named in
        it, and the lines of equal stress; returns the axes."""
        from matplotlib import patheffects

        if ax is None:
            from morphogen.viz.figures import _figure

            ax = _figure(6.0, 4.5).subplots()
        names, every = self._stack(among)
        every = np.where(np.isfinite(every), every, 1e30)
        logs = np.log(every)
        ink, grey = "#191919", "#666666"
        # the mechanisms on a finer grid, each over the least of the others: smooth borders
        fx, fy = (np.linspace(v[0], v[-1], 241) for v in (self.x, self.y))
        fine = np.stack([_bilinear(self.x, self.y, z, fx, fy) for z in logs])
        halo = [patheffects.withStroke(linewidth=3.0, foreground="white")]
        for k, name in enumerate(names):
            others = np.delete(fine, k, axis=0)
            lead = (others.min(axis=0) if len(others) else np.full(fine[k].shape, 1e30)) - fine[k]
            if not (lead > 0).any():
                continue
            ax.contourf(fx, fy, lead, levels=[0.0, np.inf], colors=[COLORS.get(name, "#9c9c9c")],
                        alpha=0.35)  # fmt: skip
            if (lead < 0).any():
                ax.contour(fx, fy, lead, levels=[0.0], colors="white", linewidths=2.0)
            for j, i in _inside(lead > 0):
                ax.text(fx[i], fy[j], name, ha="center", va="center", color=ink, fontsize=9,
                        fontweight="bold", path_effects=halo, zorder=5)  # fmt: skip
        lines = ax.contour(fx, fy, np.exp(fine.min(axis=0)), levels=levels, colors=grey,
                           linewidths=0.8)  # fmt: skip
        suffix = f" {unit}" if unit else ""
        ax.clabel(lines, fmt=lambda v: f"{v:g}{suffix}", fontsize=8, colors=ink)
        ax.set_xlabel(self.names[0])
        ax.set_ylabel(self.names[1])
        return ax


def _bilinear(x, y, z, fx, fy) -> np.ndarray:
    rows = np.array([np.interp(fx, x, row) for row in z])
    return np.array([np.interp(fy, y, column) for column in rows.T]).T


def _inside(mask: np.ndarray, least: float = 0.02) -> list[tuple[int, int]]:
    """For each connected region of a mask, the point farthest from its border; regions below a
    share ``least`` of the whole are left out, unless none is larger."""
    from scipy.ndimage import distance_transform_edt, label

    regions, count = label(mask)
    sizes = np.bincount(regions.ravel(), minlength=count + 1)[1:]
    large = np.flatnonzero(sizes >= min(least * mask.size, sizes.max())) + 1
    depth = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    out = []
    for k in large:
        j, i = np.unravel_index(int(np.argmax(np.where(regions == k, depth, -1.0))), depth.shape)
        out.append((int(j), int(i)))
    return out


def failure_map(make: Callable, x, y, *, names=("x", "y")) -> FailureMap:
    """The map of the mechanisms of a core over two sizes: ``make(x, y)`` gives the stress of each
    mechanism at a point (:func:`core_mechanisms`, :func:`honeycomb_mechanisms`, or any mapping
    from names to stresses), for the values ``x`` and ``y``, ascending."""
    x, y = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    if min(len(x), len(y)) < 2 or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("failure_map: two ascending values at least of each size")
    points = [[make(float(a), float(b)) for a in x] for b in y]
    every = list(dict.fromkeys(n for row in points for p in row for n in p))
    if not every:
        raise ValueError("failure_map: no mechanism occurs")
    stresses = {n: np.array([[float(p.get(n, math.inf)) for p in row] for row in points])
                for n in every}  # fmt: skip
    return FailureMap(x, y, stresses, tuple(names))
