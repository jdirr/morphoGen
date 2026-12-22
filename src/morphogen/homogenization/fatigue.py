"""Multiaxial high-cycle fatigue: criteria on the stress histories of a cycle.

In the high-cycle regime a material stays elastic at the scale of the cell, and whether
a point lasts is read from the cycle of its stress: an amplitude of shear, which
initiates the cracks, and a normal or hydrostatic stress, which opens them. The criteria
below judge the stresses of the points of a cell along a cycle of a loading path (its
fields at each step: :func:`path_fatigue`), or any history of stresses (``steps x ... x
6``, Voigt components 11, 22, 33, 23, 31, 12).

*The amplitude of a multiaxial cycle.* The deviator of the stress describes a closed
path in the five-dimensional space of deviators, with the norm ``sqrt(J2) = sqrt(s : s /
2)``. Its amplitude is the radius of the smallest hypersphere that holds the path, and
its mean the centre of that hypersphere (Papadopoulos et al. 1997; the longest chord, which
does not see the phase of the components, is not used): half the range of a
proportional cycle, the larger of ``σ_a / sqrt(3)`` and ``τ_a`` for a tension and a
torsion a quarter of a cycle apart. The hypersphere is found by Frank and Wolfe's
iteration with away steps on the dual problem (Yıldırım 2008), from the two points
farthest apart: at once for a proportional cycle.

*Criteria* (``f``: the fatigue limit in fully reversed tension or bending, ``t``: in
fully reversed torsion, ``f0``: in repeated tension, the largest stress of a cycle from
zero; each criterion gives an equivalent stress, to be compared with its limit):

* :class:`Crossland` (1956): ``sqrt(J2)_a + α σ_H,max <= β``, ``σ_H`` the hydrostatic
  stress; ``α = 3 t / f - sqrt(3)``, ``β = t``.
* :class:`Sines` (1959): ``sqrt(J2)_a + α σ_H,mean <= β``; ``α = 6 t / f0 - sqrt(3)``,
  ``β = t``.
* :class:`DangVan` (1973; Dang Van, Griveau & Message 1989): at each instant, Tresca's
  shear of the deviator less its mean (the stress of a grain that has shaken down in
  its elastic matrix) and the hydrostatic stress, ``max_t [τ(t) + α σ_H(t)] <= β``;
  ``α = 3 t / f - 3 / 2``, ``β = t``.
* :class:`Findley` (1959), a critical plane: ``max_n [τ_a(n) + k σ_n,max(n)] <= λ`` over
  the planes of normal ``n``, ``τ_a`` the amplitude of the shear vector of the plane
  (the radius of the smallest circle that holds its path) and ``σ_n,max`` its largest
  normal stress; with ``r = f / t``, ``k = (2 - r) / (2 sqrt(r - 1))`` and ``λ = t
  sqrt(1 + k²)``.
* :class:`Matake` (1977): ``τ_a + k σ_n,max <= λ`` on the plane of the largest shear
  amplitude; ``k = 2 t / f - 1``, ``λ = t``.

The planes are searched on a spiral of normals over a hemisphere, then around the best
of them by grids three times finer at each of four levels.

*Finite lives* (:class:`FiniteLife`). With the two limits replaced by the S–N curves of
the two tests, ``f(N)`` and ``t(N)`` (``t(N)`` and ``f0(N)`` for Sines;
:class:`~morphogen.homogenization.sn_curves.SNCurve`), the criterion at a life ``N`` is
the one calibrated on their stresses at ``N``, and the life of a point is the ``N`` at
which its utilization reaches 1: the first on a grid of lives a twentieth of a decade
apart, then refined by bisection. Both tests are found again exactly, whatever the two
curves; beyond knees where both curves stay at their endurance limits, a point below its
limit lasts forever. Findley's critical plane depends on ``k(N)`` when the two curves do
not have the same slope: it is searched again at the ``k`` of the life found until the
life no longer moves it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen._jit import njit, prange
from morphogen.homogenization.sn_curves import SNCurve, curve_from_config

#: The criteria by their names in configurations
CRITERIA = ("crossland", "sines", "dang_van", "findley", "matake")
#: Normals of the first search of a critical plane (a spiral over a hemisphere)
PLANES = 400
_SQRT2 = math.sqrt(2.0)


# -- the smallest ball of a path ------------------------------------------------------------


@njit(cache=True)
def _ball(points, tol, weights, centre):
    """The smallest ball that holds ``points`` (rows): its radius, to the relative
    accuracy ``tol``, and its ``centre`` (written); ``weights``: a work array, one value
    per point."""
    n, d = points.shape
    first, best = 0, -1.0
    for i in range(n):
        dist = 0.0
        for c in range(d):
            dist += (points[i, c] - points[0, c]) ** 2
        if dist > best:
            best, first = dist, i
    second, best = first, -1.0
    for i in range(n):
        dist = 0.0
        for c in range(d):
            dist += (points[i, c] - points[first, c]) ** 2
        if dist > best:
            best, second = dist, i
    for i in range(n):
        weights[i] = 0.0
    weights[first] += 0.5
    weights[second] += 0.5
    for c in range(d):
        centre[c] = 0.5 * (points[first, c] + points[second, c])
    if best <= 0.0:
        return 0.0
    bound = (1.0 + tol) ** 2 - 1.0
    far_dist = 0.25 * best
    for _ in range(100 * n + 1000):
        gamma, far, near = 0.0, 0, -1
        far_dist, near_dist = -1.0, math.inf
        for i in range(n):
            dist = 0.0
            for c in range(d):
                dist += (points[i, c] - centre[c]) ** 2
            if dist > far_dist:
                far_dist, far = dist, i
            if weights[i] > 0.0:
                gamma += weights[i] * dist
                if dist < near_dist:
                    near_dist, near = dist, i
        if gamma <= 0.0:
            break
        plus = far_dist / gamma - 1.0
        minus = 1.0 - near_dist / gamma
        if plus <= bound and minus <= bound:
            break
        if plus > minus:  # towards the farthest point
            step = plus / (2.0 * (1.0 + plus))
            for i in range(n):
                weights[i] *= 1.0 - step
            weights[far] += step
            for c in range(d):
                centre[c] = (1.0 - step) * centre[c] + step * points[far, c]
        else:  # away from the nearest point of the support
            limit = weights[near] / (1.0 - weights[near])
            step = limit if near_dist <= 0.0 else min(limit, minus / (2.0 * (1.0 - minus)))
            for i in range(n):
                weights[i] *= 1.0 + step
            weights[near] = 0.0 if step >= limit else weights[near] - step
            for c in range(d):
                centre[c] = (1.0 + step) * centre[c] - step * points[near, c]
    far_dist = 0.0
    for i in range(n):
        dist = 0.0
        for c in range(d):
            dist += (points[i, c] - centre[c]) ** 2
        if dist > far_dist:
            far_dist = dist
    return math.sqrt(far_dist)


@njit(parallel=True, cache=True)
def _amplitudes(vectors, tol, centres, radii):
    """The smallest balls of the paths ``vectors`` (steps x points x d) of each point."""
    steps, n, d = vectors.shape
    for p in prange(n):
        path = np.empty((steps, d))
        for t in range(steps):
            for c in range(d):
                path[t, c] = vectors[t, p, c]
        centre = np.empty(d)
        radii[p] = _ball(path, tol, np.empty(steps), centre)
        for c in range(d):
            centres[p, c] = centre[c]


@njit(cache=True)
def _tresca(s):
    """Tresca's shear (half the difference of the extreme principal values) of a
    deviator in Voigt components."""
    j2 = 0.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]) + s[3] * s[3] + s[4] * s[4] + s[5] * s[5]
    if j2 <= 0.0:
        return 0.0
    j3 = (
        s[0] * s[1] * s[2]
        + 2.0 * s[3] * s[4] * s[5]
        - s[0] * s[3] * s[3]
        - s[1] * s[4] * s[4]
        - s[2] * s[5] * s[5]
    )
    cos3 = 1.5 * math.sqrt(3.0) * j3 / j2**1.5
    cos3 = min(1.0, max(-1.0, cos3))
    theta = math.acos(cos3) / 3.0  # Lode's angle, in [0, π/3]
    return math.sqrt(j2) * math.sin(theta + math.pi / 3.0)


@njit(parallel=True, cache=True)
def _dang_van(deviators, hydro, means, alpha, out):
    """``max_t [τ(t) + α σ_H(t)]`` of each point, ``τ`` Tresca's shear of its deviator
    less its mean."""
    steps, n, _ = deviators.shape
    for p in prange(n):
        s = np.empty(6)
        best = -math.inf
        for t in range(steps):
            for c in range(6):
                s[c] = deviators[t, p, c] - means[p, c]
            value = _tresca(s) + alpha * hydro[t, p]
            if value > best:
                best = value
        out[p] = best


@njit(parallel=True, cache=True)
def _shaken_shears(deviators, means, out):
    """Tresca's shear ``τ(t)`` of the deviator less its mean, at each step of each point
    (``deviators``: steps x points x 6)."""
    steps, n, _ = deviators.shape
    for p in prange(n):
        s = np.empty(6)
        for t in range(steps):
            for c in range(6):
                s[c] = deviators[t, p, c] - means[p, c]
            out[t, p] = _tresca(s)


# -- critical planes ---------------------------------------------------------------------------


def _spiral(count: int) -> np.ndarray:
    """Normals spread over a hemisphere (a Fibonacci spiral)."""
    k = np.arange(count) + 0.5
    z = 1.0 - k / count
    angle = math.pi * (1.0 + math.sqrt(5.0)) * k
    r = np.sqrt(1.0 - z * z)
    return np.ascontiguousarray(np.stack([r * np.cos(angle), r * np.sin(angle), z], axis=1))


@njit(cache=True)
def _plane(stress, normal, tol, shear, weights, centre):
    """The amplitude of the shear vector and the largest normal stress of the plane of
    ``normal`` along the stresses ``stress`` (steps x 6); ``shear`` (steps x 3),
    ``weights`` and ``centre``: work arrays."""
    steps = stress.shape[0]
    nx, ny, nz = normal[0], normal[1], normal[2]
    largest = -math.inf
    for t in range(steps):
        s = stress[t]
        tx = s[0] * nx + s[5] * ny + s[4] * nz
        ty = s[5] * nx + s[1] * ny + s[3] * nz
        tz = s[4] * nx + s[3] * ny + s[2] * nz
        sn = tx * nx + ty * ny + tz * nz
        shear[t, 0] = tx - sn * nx
        shear[t, 1] = ty - sn * ny
        shear[t, 2] = tz - sn * nz
        if sn > largest:
            largest = sn
    return _ball(shear, tol, weights, centre), largest


@njit(parallel=True, cache=True)
def _critical_planes(stress, normals, ks, matake, tol, values, planes, shears, pressures):
    """The critical plane of each point (``stress``: steps x points x 6): the value of
    its criterion, its normal, its shear amplitude and its largest normal stress.
    ``matake``: the plane of the largest shear amplitude (among the planes within a
    thousandth of it, that of the largest value); otherwise that of the largest value
    ``τ_a + k σ_n,max``, ``k`` that of the point in ``ks``."""
    steps, n, _ = stress.shape
    m = normals.shape[0]
    spacing = math.sqrt(2.0 * math.pi / m)
    starts = 6
    for p in prange(n):
        k = ks[p]
        history = np.empty((steps, 6))
        for t in range(steps):
            for c in range(6):
                history[t, c] = stress[t, p, c]
        shear = np.empty((steps, 3))
        weights = np.empty(steps)
        centre = np.empty(3)
        # the best normals of the spiral, for the objective of the search
        top = np.full(starts, -math.inf)
        index = np.zeros(starts, dtype=np.int64)
        for j in range(m):
            amplitude, largest = _plane(history, normals[j], tol, shear, weights, centre)
            objective = amplitude if matake else amplitude + k * largest
            worst = 0
            for q in range(1, starts):
                if top[q] < top[worst]:
                    worst = q
            if objective > top[worst]:
                top[worst], index[worst] = objective, j
        found = np.empty((starts, 5))  # objective, amplitude, largest, and the normal below
        found_normals = np.empty((starts, 3))
        trial = np.empty(3)
        e1 = np.empty(3)
        e2 = np.empty(3)
        for q in range(starts):
            best = normals[index[q]].copy()
            amplitude, largest = _plane(history, best, tol, shear, weights, centre)
            objective = amplitude if matake else amplitude + k * largest
            step = 0.5 * spacing
            for _ in range(4):
                # two tangents of the sphere at the best normal
                a = 0 if abs(best[0]) < 0.9 else 1
                e1[:] = 0.0
                e1[a] = 1.0
                dot = e1[0] * best[0] + e1[1] * best[1] + e1[2] * best[2]
                for c in range(3):
                    e1[c] -= dot * best[c]
                norm = math.sqrt(e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2)
                for c in range(3):
                    e1[c] /= norm
                e2[0] = best[1] * e1[2] - best[2] * e1[1]
                e2[1] = best[2] * e1[0] - best[0] * e1[2]
                e2[2] = best[0] * e1[1] - best[1] * e1[0]
                origin = best.copy()
                for i in range(-2, 3):
                    for j in range(-2, 3):
                        if i == 0 and j == 0:
                            continue
                        for c in range(3):
                            trial[c] = origin[c] + step * (i * e1[c] + j * e2[c])
                        norm = math.sqrt(trial[0] ** 2 + trial[1] ** 2 + trial[2] ** 2)
                        for c in range(3):
                            trial[c] /= norm
                        amp, big = _plane(history, trial, tol, shear, weights, centre)
                        value = amp if matake else amp + k * big
                        if value > objective:
                            objective, amplitude, largest = value, amp, big
                            best[:] = trial
                step /= 3.0
            found[q, 0], found[q, 1], found[q, 2] = objective, amplitude, largest
            found_normals[q] = best
        choice, chosen = 0, -math.inf
        peak = found[:, 0].max()
        for q in range(starts):
            if matake and found[q, 0] < 0.999 * peak:
                continue
            value = found[q, 1] + k * found[q, 2]
            if value > chosen:
                chosen, choice = value, q
        values[p] = chosen
        shears[p] = found[choice, 1]
        pressures[p] = found[choice, 2]
        for c in range(3):
            planes[p, c] = found_normals[choice, c]


# -- measures of a history ---------------------------------------------------------------------


def _history(history) -> np.ndarray:
    stress = np.asarray(history, dtype=float)
    if stress.ndim < 2 or stress.shape[-1] != 6 or stress.shape[0] < 2:
        raise ValueError(
            "fatigue: the stresses of a cycle, steps x ... x 6 (Voigt components 11, 22, "
            "33, 23, 31, 12), at two steps at least"
        )
    if not np.all(np.isfinite(stress)):
        raise ValueError("fatigue: stresses that are not finite")
    return stress


def hydrostatic(history) -> np.ndarray:
    """The hydrostatic stress ``tr σ / 3`` of the stresses of a history (steps x ...)."""
    return _history(history)[..., :3].mean(axis=-1)


def stress_amplitude(history, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """The amplitude and the mean of the deviator of a cycle of stresses (``history``:
    steps x ... x 6): ``sqrt(J2)_a``, the radius of the smallest hypersphere that holds
    the path of the deviator (norm ``sqrt(s : s / 2)``; to the relative accuracy
    ``tol``), and its centre, the mean deviator (... x 6)."""
    stress = _history(history)
    shape = stress.shape[1:-1]
    flat = stress.reshape(stress.shape[0], -1, 6)
    deviator = flat.copy()
    deviator[..., :3] -= flat[..., :3].mean(axis=-1, keepdims=True)
    # components whose Euclidean norm is sqrt(J2)
    scale = np.array([1.0, 1.0, 1.0, _SQRT2, _SQRT2, _SQRT2]) / _SQRT2
    vectors = np.ascontiguousarray(deviator * scale)
    centres = np.zeros((flat.shape[1], 6))
    radii = np.zeros(flat.shape[1])
    _amplitudes(vectors, float(tol), centres, radii)
    return radii.reshape(shape), (centres / scale).reshape(*shape, 6)


# -- criteria -------------------------------------------------------------------------------------


def _positive(name: str, **values) -> None:
    for key, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name}: a positive {key}, got {value!r}")


def _ratio(name: str, bending: float, torsion: float, low: float, high: float) -> float:
    """The ratio of the torsion limit to the bending limit, within the bounds for which
    the criterion has a meaning (a normal stress that lowers the limit)."""
    _positive(name, bending=bending, torsion=torsion)
    ratio = torsion / bending
    if not low <= ratio <= high:
        raise ValueError(
            f"{name}: a torsion limit between {low:.3g} and {high:.3g} times the bending "
            f"limit, got {ratio:.3g} times"
        )
    return ratio


@dataclass(frozen=True)
class Crossland:
    """Crossland's criterion (see the module): ``sqrt(J2)_a + alpha σ_H,max <= beta``."""

    alpha: float
    beta: float
    name = "crossland"

    def __post_init__(self) -> None:
        _positive("Crossland", beta=self.beta)
        if not (math.isfinite(self.alpha) and self.alpha >= 0):
            raise ValueError("Crossland: alpha of 0 or more")

    @classmethod
    def from_limits(cls, bending: float, torsion: float) -> Crossland:
        """From the fatigue limits in fully reversed bending (or tension) and torsion."""
        ratio = _ratio("Crossland", bending, torsion, 1.0 / math.sqrt(3.0), math.inf)
        return cls(3.0 * ratio - math.sqrt(3.0), float(torsion))

    @property
    def limit(self) -> float:
        return self.beta

    def equivalent(self, history) -> np.ndarray:
        """The equivalent stress of each point, to be compared with :attr:`limit`."""
        amplitude, _ = stress_amplitude(history)
        return amplitude + self.alpha * hydrostatic(history).max(axis=0)


@dataclass(frozen=True)
class Sines:
    """Sines' criterion (see the module): ``sqrt(J2)_a + alpha σ_H,mean <= beta``, the
    mean of the hydrostatic stress being that of its extremes over the cycle."""

    alpha: float
    beta: float
    name = "sines"

    def __post_init__(self) -> None:
        _positive("Sines", beta=self.beta)
        if not (math.isfinite(self.alpha) and self.alpha >= 0):
            raise ValueError("Sines: alpha of 0 or more")

    @classmethod
    def from_limits(cls, torsion: float, repeated: float) -> Sines:
        """From the fatigue limits in fully reversed torsion and in repeated tension (the
        largest stress of a cycle from zero)."""
        _positive("Sines", torsion=torsion, repeated=repeated)
        alpha = 6.0 * torsion / repeated - math.sqrt(3.0)
        if alpha < 0:
            raise ValueError(
                "Sines: a limit in repeated tension below 2 sqrt(3) times the torsion limit"
            )
        return cls(alpha, float(torsion))

    @property
    def limit(self) -> float:
        return self.beta

    def equivalent(self, history) -> np.ndarray:
        amplitude, _ = stress_amplitude(history)
        hydro = hydrostatic(history)
        return amplitude + self.alpha * 0.5 * (hydro.max(axis=0) + hydro.min(axis=0))


@dataclass(frozen=True)
class DangVan:
    """Dang Van's criterion (see the module): ``max_t [τ(t) + alpha σ_H(t)] <= beta``."""

    alpha: float
    beta: float
    name = "dang_van"

    def __post_init__(self) -> None:
        _positive("DangVan", beta=self.beta)
        if not (math.isfinite(self.alpha) and self.alpha >= 0):
            raise ValueError("DangVan: alpha of 0 or more")

    @classmethod
    def from_limits(cls, bending: float, torsion: float) -> DangVan:
        """From the fatigue limits in fully reversed bending (or tension) and torsion."""
        ratio = _ratio("DangVan", bending, torsion, 0.5, math.inf)
        return cls(3.0 * ratio - 1.5, float(torsion))

    @property
    def limit(self) -> float:
        return self.beta

    def equivalent(self, history) -> np.ndarray:
        stress = _history(history)
        shape = stress.shape[1:-1]
        _, mean = stress_amplitude(stress)
        flat = stress.reshape(stress.shape[0], -1, 6)
        hydro = flat[..., :3].mean(axis=-1)
        deviator = flat.copy()
        deviator[..., :3] -= hydro[..., None]
        out = np.zeros(flat.shape[1])
        _dang_van(np.ascontiguousarray(deviator), np.ascontiguousarray(hydro),
                  np.ascontiguousarray(mean.reshape(-1, 6)), float(self.alpha), out)  # fmt: skip
        return out.reshape(shape)


def _search_planes(flat, ks, planes: int, matake: bool) -> dict:
    """The critical planes of the points of ``flat`` (steps x points x 6), each with its
    coefficient ``k`` in ``ks``: the value, the normal, the shear amplitude and the
    largest normal stress of each."""
    n = flat.shape[1]
    values, shears, pressures = np.zeros(n), np.zeros(n), np.zeros(n)
    normals = np.zeros((n, 3))
    _critical_planes(flat, _spiral(planes), np.ascontiguousarray(ks, dtype=float), matake,
                     1e-7, values, normals, shears, pressures)  # fmt: skip
    return {"equivalent": values, "normal": normals, "shear": shears, "normal_stress": pressures}


class _CriticalPlane:
    """The criteria of a critical plane: ``τ_a + k σ_n,max <= limit`` on a plane."""

    k: float
    limit: float
    planes: int
    _matake = False

    def critical_plane(self, history) -> dict:
        """The critical plane of each point: the ``equivalent`` stress of the criterion,
        the ``normal`` of the plane (... x 3), its ``shear`` amplitude and its largest
        ``normal_stress``."""
        stress = _history(history)
        shape = stress.shape[1:-1]
        flat = np.ascontiguousarray(stress.reshape(stress.shape[0], -1, 6))
        found = _search_planes(flat, np.full(flat.shape[1], float(self.k)), self.planes,
                               self._matake)  # fmt: skip
        return {
            "equivalent": found["equivalent"].reshape(shape),
            "normal": found["normal"].reshape(*shape, 3),
            "shear": found["shear"].reshape(shape),
            "normal_stress": found["normal_stress"].reshape(shape),
        }

    def equivalent(self, history) -> np.ndarray:
        return self.critical_plane(history)["equivalent"]

    def _check(self, name: str) -> None:
        _positive(name, limit=self.limit)
        if not (math.isfinite(self.k) and self.k >= 0):
            raise ValueError(f"{name}: k of 0 or more")
        if self.planes < 20:
            raise ValueError(f"{name}: 20 planes at least for the first search")


@dataclass(frozen=True)
class Findley(_CriticalPlane):
    """Findley's criterion (see the module): ``max_n [τ_a(n) + k σ_n,max(n)] <= limit``;
    ``planes``: the normals of the first search."""

    k: float
    limit: float
    planes: int = PLANES
    name = "findley"

    def __post_init__(self) -> None:
        self._check("Findley")

    @classmethod
    def from_limits(cls, bending: float, torsion: float, planes: int = PLANES) -> Findley:
        """From the fatigue limits in fully reversed bending (or tension) and torsion."""
        ratio = 1.0 / _ratio("Findley", bending, torsion, 0.5, 1.0 - 1e-12)
        k = (2.0 - ratio) / (2.0 * math.sqrt(ratio - 1.0))
        return cls(k, float(torsion) * math.sqrt(1.0 + k * k), planes)


@dataclass(frozen=True)
class Matake(_CriticalPlane):
    """Matake's criterion (see the module): ``τ_a + k σ_n,max <= limit`` on the plane of
    the largest shear amplitude; ``planes``: the normals of the first search."""

    k: float
    limit: float
    planes: int = PLANES
    name = "matake"
    _matake = True

    def __post_init__(self) -> None:
        self._check("Matake")

    @classmethod
    def from_limits(cls, bending: float, torsion: float, planes: int = PLANES) -> Matake:
        """From the fatigue limits in fully reversed bending (or tension) and torsion."""
        ratio = _ratio("Matake", bending, torsion, 0.5, math.inf)
        return cls(2.0 * ratio - 1.0, float(torsion), planes)


# -- finite lives ------------------------------------------------------------------------------

#: The lives between which the criteria in finite life search the life of a point, by default
LIVES = (1e3, 1e10)
#: The step of the first search of a life, in decades
_DECADE = 0.05
#: The bounds of the ratio of the torsion limit to the bending limit of each criterion
_RATIOS = {"crossland": (1.0 / math.sqrt(3.0), math.inf), "dang_van": (0.5, math.inf),
           "matake": (0.5, math.inf), "findley": (0.5, 1.0 - 1e-12)}  # fmt: skip


def _curve(value, label: str) -> SNCurve | None:
    if value is None or isinstance(value, SNCurve):
        return value
    if isinstance(value, dict):
        try:
            return curve_from_config(value)
        except ValueError as exc:
            raise ValueError(f"FiniteLife: the {label} curve: {exc}") from None
    raise ValueError(f"FiniteLife: the {label} curve, an SNCurve or a mapping of its strength "
                     "and slope")  # fmt: skip


@dataclass(frozen=True)
class FiniteLife:
    """A criterion of :data:`CRITERIA` in finite life (see the module): its fatigue limits
    replaced by the S–N curves of fully reversed tests
    (:class:`~morphogen.homogenization.sn_curves.SNCurve`, their stresses amplitudes),
    ``bending`` (or tension) and ``torsion``, or for Sines ``torsion`` and ``repeated``
    (the largest stress of a cycle from zero); the criterion at a life ``N`` is the one
    calibrated on their stresses at ``N`` (:meth:`at`). The life of a point is the ``N`` at
    which its utilization reaches 1 (:meth:`life`), searched from ``lowest`` to ``highest``
    cycles, or over the part of that range where the ratio of the two curves keeps the
    criterion meaningful (:attr:`span`); its equivalent stress and its utilization are
    those of the criterion at the design life ``cycles`` (by default the reference life of
    the torsion curve)."""

    criterion: str
    bending: SNCurve | None = None
    torsion: SNCurve | None = None
    repeated: SNCurve | None = None
    cycles: float | None = None
    planes: int = PLANES
    lowest: float = LIVES[0]
    highest: float = LIVES[1]

    def __post_init__(self) -> None:
        if self.criterion not in CRITERIA:
            raise ValueError(
                f"FiniteLife: the criterion is one of {list(CRITERIA)}, got {self.criterion!r}"
            )
        for label in ("bending", "torsion", "repeated"):
            object.__setattr__(self, label, _curve(getattr(self, label), label))
        needed = ("torsion", "repeated") if self.criterion == "sines" else ("bending", "torsion")
        given = [label for label in ("bending", "torsion", "repeated") if getattr(self, label)]
        if sorted(given) != sorted(needed):
            raise ValueError(f"FiniteLife: the criterion {self.criterion!r} takes the curves "
                             f"{list(needed)}, got {given}")  # fmt: skip
        _positive("FiniteLife", lowest=self.lowest, highest=self.highest)
        if not self.lowest < self.highest:
            raise ValueError("FiniteLife: a lowest life below the highest")
        if self.cycles is not None:
            _positive("FiniteLife", cycles=self.cycles)
        if int(self.planes) < 20:
            raise ValueError("FiniteLife: 20 planes at least for the first search")
        grid = self._grid()
        meaningful = self._meaningful(grid)
        if not meaningful.any():
            raise ValueError(
                f"FiniteLife ({self.criterion}): the ratio of its curves keeps it meaningful "
                f"at no life from {self.lowest:.3g} to {self.highest:.3g} cycles"
            )
        # the longest run of the lives searched where it has a meaning (one for two power laws)
        edges = np.flatnonzero(np.diff(np.r_[0, meaningful.astype(int), 0]))
        runs = list(zip(edges[::2], edges[1::2] - 1, strict=True))
        first, last = max(runs, key=lambda run: run[1] - run[0])
        object.__setattr__(self, "_span", (int(first), int(last)))

    @property
    def span(self) -> tuple[float, float]:
        """The lives between which the criterion has a meaning and its lives are searched:
        ``lowest`` and ``highest``, or narrower where the ratio of the two curves leaves the
        range of the criterion (a torsion strength between ``1 / sqrt(3)`` and infinite
        times the bending strength for Crossland, between 1/2 and infinite for Dang Van and
        Matake, between 1/2 and 1 for Findley; a repeated tension below ``2 sqrt(3)`` times
        the torsion for Sines)."""
        grid = self._grid()
        first, last = self._span
        return float(10.0 ** grid[first]), float(10.0 ** grid[last])

    @property
    def name(self) -> str:
        return self.criterion

    @property
    def design(self) -> float:
        """The life at which :attr:`limit`, :meth:`equivalent` and the utilization are
        read."""
        return float(self.torsion.cycles if self.cycles is None else self.cycles)

    def at(self, cycles: float):
        """The criterion at the life ``cycles``, calibrated on the stresses of the curves
        there."""
        n = float(cycles)
        if self.criterion == "sines":
            return Sines.from_limits(self.torsion.stress(n), self.repeated.stress(n))
        cls = {"crossland": Crossland, "dang_van": DangVan, "findley": Findley,
               "matake": Matake}[self.criterion]  # fmt: skip
        extra = {"planes": int(self.planes)} if self.criterion in ("findley", "matake") else {}
        return cls.from_limits(self.bending.stress(n), self.torsion.stress(n), **extra)

    @property
    def limit(self) -> float:
        return self.at(self.design).limit

    def equivalent(self, history) -> np.ndarray:
        """The equivalent stress of each point at the design life, to be compared with
        :attr:`limit`."""
        return self.at(self.design).equivalent(history)

    def _grid(self) -> np.ndarray:
        low, high = math.log10(self.lowest), math.log10(self.highest)
        return np.linspace(low, high, max(2, math.ceil((high - low) / _DECADE) + 1))

    def _meaningful(self, logs) -> np.ndarray:
        """Whether the ratio of the curves at the lives ``10**logs`` keeps the criterion
        meaningful."""
        n = 10.0 ** np.asarray(logs, dtype=float)
        torsion = np.asarray(self.torsion.stress(n), dtype=float)
        if self.criterion == "sines":
            return 6.0 * torsion / np.asarray(self.repeated.stress(n)) - math.sqrt(3.0) >= 0.0
        ratio = torsion / np.asarray(self.bending.stress(n), dtype=float)
        low, high = _RATIOS[self.criterion]
        return (ratio >= low) & (ratio <= high)

    def _constants(self, logs):
        """The coefficient (``α`` or ``k``) and the limit of the criterion at the lives
        ``10**logs`` (where it has a meaning)."""
        n = 10.0 ** np.asarray(logs, dtype=float)
        torsion = np.asarray(self.torsion.stress(n), dtype=float)
        if self.criterion == "sines":
            return 6.0 * torsion / np.asarray(self.repeated.stress(n)) - math.sqrt(3.0), torsion
        ratio = torsion / np.asarray(self.bending.stress(n), dtype=float)
        if self.criterion == "crossland":
            return 3.0 * ratio - math.sqrt(3.0), torsion
        if self.criterion == "dang_van":
            return 3.0 * ratio - 1.5, torsion
        if self.criterion == "matake":
            return 2.0 * ratio - 1.0, torsion
        r = 1.0 / ratio
        k = (2.0 - r) / (2.0 * np.sqrt(r - 1.0))
        return k, torsion * np.sqrt(1.0 + k * k)

    def _features(self, flat, ks=None):
        """What the utilization of the points of ``flat`` (steps x points x 6) needs, their
        lives aside: a shear and a pressure per point, or for Dang Van those of each step;
        the critical planes found with the coefficients ``ks``."""
        if self.criterion in ("crossland", "sines"):
            amplitude, _ = stress_amplitude(flat)
            hydro = hydrostatic(flat)
            if self.criterion == "crossland":
                return amplitude, hydro.max(axis=0)
            return amplitude, 0.5 * (hydro.max(axis=0) + hydro.min(axis=0))
        if self.criterion == "dang_van":
            _, mean = stress_amplitude(flat)
            hydro = flat[..., :3].mean(axis=-1)
            deviator = flat.copy()
            deviator[..., :3] -= hydro[..., None]
            shears = np.zeros(hydro.shape)
            _shaken_shears(np.ascontiguousarray(deviator), np.ascontiguousarray(mean), shears)
            return shears, np.ascontiguousarray(hydro)
        found = _search_planes(flat, ks, int(self.planes), self.criterion == "matake")
        return found["shear"], found["normal_stress"]

    def _utilization(self, features, logs):
        coefficient, limit = self._constants(logs)
        shear, pressure = features
        if self.criterion == "dang_van":
            return (shear + coefficient * pressure).max(axis=0) / limit
        return (shear + coefficient * pressure) / limit

    def _solve(self, features, count: int) -> np.ndarray:
        """The lives of ``count`` points: the first life of the grid of the lives searched
        (a twentieth of a decade apart) at which the utilization reaches 1, then bisection
        in its interval; NaN where it lies beyond the lives where the criterion has a
        meaning, when they are narrower than those searched."""
        full = self._grid()
        first, last = self._span
        grid = full[first : last + 1]
        lives = np.full(count, np.inf if last == full.size - 1 else np.nan)
        low, high = np.zeros(count), np.zeros(count)
        open_, bracketed = np.ones(count, dtype=bool), np.zeros(count, dtype=bool)
        for j, level in enumerate(grid):
            hit = open_ & (self._utilization(features, level) >= 1.0)
            if j == 0:
                lives[hit] = self.lowest if first == 0 else np.nan
            else:
                low[hit], high[hit] = grid[j - 1], level
                bracketed |= hit
            open_ &= ~hit
            if not open_.any():
                break
        index = np.flatnonzero(bracketed)
        if index.size:
            shear, pressure = features
            sub = (shear[:, index], pressure[:, index]) if shear.ndim == 2 else (
                shear[index], pressure[index])  # fmt: skip
            lo, hi = low[index], high[index]
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                above = self._utilization(sub, mid) >= 1.0
                hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
            lives[index] = 10.0**hi
        return lives

    def life(self, history) -> np.ndarray:
        """The life of each point of a cycle of stresses ``history`` (steps x ... x 6): the
        number of cycles at which the utilization of the criterion reaches 1; infinite
        where it stays below 1 up to ``highest``, ``lowest`` where it is above it there;
        NaN where the life lies beyond the lives where the criterion has a meaning
        (:attr:`span`). Findley's critical plane is that of the criterion at the life
        found: searched again at its coefficient ``k`` until the life no longer moves it."""
        stress = _history(history)
        shape = stress.shape[1:-1]
        flat = np.ascontiguousarray(stress.reshape(stress.shape[0], -1, 6))
        n = flat.shape[1]
        first, last = self._span
        grid = self._grid()
        reference = min(max(math.log10(self.design), grid[first]), grid[last])
        ks = np.full(n, float(self._constants(reference)[0]))
        features = self._features(flat, ks)
        lives = self._solve(features, n)
        if self.criterion == "findley":
            for _ in range(8):
                found_logs = np.log10(np.where(np.isfinite(lives), lives, 10.0 ** grid[last]))
                target = np.clip(found_logs, grid[first], grid[last])
                moved_k = np.asarray(self._constants(target)[0], dtype=float)
                moved = np.abs(moved_k - ks) > 1e-9 * np.maximum(1.0, np.abs(ks))
                if not moved.any():
                    break
                index = np.flatnonzero(moved)
                found = _search_planes(np.ascontiguousarray(flat[:, index]), moved_k[index],
                                       int(self.planes), False)  # fmt: skip
                features[0][index] = found["shear"]
                features[1][index] = found["normal_stress"]
                ks[index] = moved_k[index]
                lives = self._solve(features, n)
        return lives.reshape(shape)


def criterion_from_config(spec):
    """A criterion from a mapping: its ``criterion`` (one of :data:`CRITERIA`) and either
    its fatigue limits (``bending`` and ``torsion``; ``torsion`` and ``repeated`` for
    Sines), its coefficients (``alpha`` and ``beta``; ``k`` and ``limit`` for the critical
    planes, with their ``planes``), or, in finite life (:class:`FiniteLife`), S–N curves in
    place of the limits (mappings of their ``strength`` and ``slope``, and their
    ``cycles``, ``knee`` and ``after`` if any) with the design life ``cycles`` and the
    ``lowest`` and ``highest`` lives searched; or a criterion of strain of
    :mod:`morphogen.homogenization.strain_life` (``smith_watson_topper``,
    ``fatemi_socie``, ``brown_miller``) with its ``curve``
    (:func:`~morphogen.homogenization.strain_life.strain_criterion_from_config`)."""
    if not isinstance(spec, dict):
        raise ValueError("fatigue: a mapping of a criterion and its limits")
    spec = dict(spec)
    from morphogen.homogenization.strain_life import (
        STRAIN_CRITERIA,
        strain_criterion_from_config,
    )

    if str(spec.get("criterion")) in STRAIN_CRITERIA:
        return strain_criterion_from_config(spec)
    name = spec.pop("criterion", None)
    classes = {"crossland": Crossland, "sines": Sines, "dang_van": DangVan,
               "findley": Findley, "matake": Matake}  # fmt: skip
    if str(name) not in classes:
        raise ValueError(f"fatigue: the criterion is one of {list(CRITERIA)}, got {name!r}")
    cls = classes[name]
    plane = name in ("findley", "matake")
    coefficients = ("k", "limit") if plane else ("alpha", "beta")
    limits = ("torsion", "repeated") if name == "sines" else ("bending", "torsion")
    if any(isinstance(spec.get(key), (dict, SNCurve)) for key in limits):
        allowed = set(limits) | {"cycles", "lowest", "highest"} | ({"planes"} if plane else set())
        unknown = sorted(set(spec) - allowed)
        if unknown or not all(isinstance(spec.get(key), (dict, SNCurve)) for key in limits):
            raise ValueError(
                f"fatigue: the criterion {name!r} in finite life takes the curves "
                f"{list(limits)} and its cycles, lowest, highest"
                + (" and planes" if plane else "")
                + (f"; unknown {unknown}" if unknown else "")
            )
        try:
            extra = {
                key: float(spec[key]) for key in ("cycles", "lowest", "highest") if key in spec
            }
            if "planes" in spec:
                extra["planes"] = int(spec["planes"])
        except (TypeError, ValueError):
            raise ValueError(f"fatigue: the cycles, lowest, highest and planes of the "
                             f"criterion {name!r} are numbers") from None  # fmt: skip
        return FiniteLife(name, **{key: spec[key] for key in limits}, **extra)
    allowed = set(coefficients) | set(limits) | ({"planes"} if plane else set())
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(
            f"fatigue: unknown parameters {unknown} of the criterion {name!r}; use "
            f"{list(limits)} or {list(coefficients)}" + (" and 'planes'" if plane else "")
        )
    try:
        values = {key: float(value) for key, value in spec.items() if key != "planes"}
        extra = {"planes": int(spec["planes"])} if "planes" in spec else {}
    except (TypeError, ValueError):
        raise ValueError(f"fatigue: the parameters of the criterion {name!r} are numbers") from None
    if all(key in values for key in coefficients) and not any(key in values for key in limits):
        return cls(*(values[key] for key in coefficients), **extra)
    if all(key in values for key in limits) and not any(key in values for key in coefficients):
        return cls.from_limits(*(values[key] for key in limits), **extra)
    raise ValueError(
        f"fatigue: the criterion {name!r} takes its limits {list(limits)} or its "
        f"coefficients {list(coefficients)}"
    )


# -- the fields of a loading path -----------------------------------------------------------------


@dataclass
class FatigueResult:
    """The fatigue of the points of a cell along a cycle: the ``equivalent`` stress of
    the criterion of each point and its ``utilization``, the equivalent stress over the
    limit (1: at the fatigue limit, or at the design life of a criterion in finite life;
    NaN where no criterion applies), the ``amplitude`` ``sqrt(J2)_a`` of the deviator,
    the largest and the mean hydrostatic stress (``hydrostatic_max``,
    ``hydrostatic_mean``), the ``times`` of the cycle, the ``weights`` of the points
    (volumes, when their support gives them), their ``support`` (mesh or image) and, for
    the criteria in finite life, the ``life`` of each point (cycles: infinite where it
    stays below its endurance; NaN where no such criterion applies)."""

    equivalent: np.ndarray
    utilization: np.ndarray
    amplitude: np.ndarray
    hydrostatic_max: np.ndarray
    hydrostatic_mean: np.ndarray
    times: np.ndarray
    weights: np.ndarray | None = field(default=None, repr=False)
    support: object | None = field(default=None, repr=False)
    life: np.ndarray | None = field(default=None, repr=False)

    @property
    def shortest(self) -> float:
        """The shortest life of the points (NaN without a criterion in finite life)."""
        if self.life is None:
            return float("nan")
        judged = self.life[~np.isnan(self.life)]
        return float(judged.min()) if judged.size else float("nan")

    @property
    def largest(self) -> float:
        """The largest utilization of the cell (NaN when no point is judged)."""
        judged = self.utilization[np.isfinite(self.utilization)]
        return float(judged.max()) if judged.size else float("nan")

    @property
    def safety(self) -> float:
        """The factor by which the stresses of the cycle may be multiplied before a
        point reaches its limit, for a loading that grows in proportion: the inverse of
        the largest utilization."""
        largest = self.largest
        return 1.0 / largest if largest > 0 else float("inf")

    def fraction(self, level: float = 1.0) -> float:
        """The share (of the volume, with ``weights``; of the points otherwise) of the
        points judged whose utilization is above ``level``."""
        judged = np.isfinite(self.utilization)
        if not judged.any():
            return float("nan")
        weights = np.ones(self.utilization.shape) if self.weights is None else self.weights
        above = judged & (self.utilization > level)
        return float(weights[above].sum() / weights[judged].sum())

    def fields(self) -> dict:
        """The fields of the points, by name (for the writers of fields)."""
        out = {
            "fatigue_utilization": self.utilization,
            "fatigue_equivalent": self.equivalent,
            "fatigue_amplitude": self.amplitude,
            "fatigue_hydrostatic_max": self.hydrostatic_max,
        }
        if self.life is not None:
            out["fatigue_life"] = self.life
        return out

    def components(self) -> dict:
        """The scalar results: the largest utilization, the safety factor and the share
        of the points beyond their limit; with criteria in finite life, the shortest
        life."""
        out = {"utilization": self.largest, "safety": self.safety, "beyond": self.fraction()}
        if self.life is not None:
            out["life"] = self.shortest
        return out


def fatigue(history, criterion, *, phases=None, weights=None, times=None, support=None,
            strain=None, distance=None):  # fmt: skip
    """The fatigue of points along a cycle of stresses (``history``: steps x ... x 6):
    a :class:`FatigueResult`. ``criterion``: one criterion for all the points, or a
    mapping of the phases to their criteria (or to mappings of them:
    :func:`criterion_from_config`), with ``phases`` the phase of each point; the points
    of the other phases are not judged. The criteria of strain
    (:mod:`morphogen.homogenization.strain_life`) read the ``strain`` of the points too
    (tensor components, of the shape of the stresses): their parameter is the equivalent,
    compared with its value at their design life. With a critical ``distance``
    (:class:`~morphogen.homogenization.critical_distance.CriticalDistance`, the volume
    method), the history of each point is first replaced by its mean over the ball of
    radius ``1.54 L`` about it, over the points of its phase that have stresses, the
    geometry that of the ``support`` (a voxel image, or a mesh whose elements are the
    points)."""
    stress = np.asarray(history, dtype=float)
    if strain is not None:
        strain = np.asarray(strain, dtype=float)
        if strain.shape != stress.shape:
            raise ValueError(
                f"fatigue: strains of the shape of the stresses {stress.shape}, got {strain.shape}"
            )
    if distance is not None:
        stress, strain = _read_over_balls(stress, strain, distance, support, phases)
    if stress.ndim >= 2 and stress.shape[-1] == 6 and np.isnan(stress).any():
        return _fatigue_of_the_solid(stress, criterion, phases, weights, times, support, strain)
    stress = _history(stress)
    shape = stress.shape[1:-1]
    amplitude, _ = stress_amplitude(stress)
    hydro = hydrostatic(stress)
    equivalent = np.full(shape, np.nan)
    utilization = np.full(shape, np.nan)
    if isinstance(criterion, dict) and "criterion" not in criterion:
        if phases is None:
            raise ValueError("fatigue: criteria by phase need the phase of each point (phases)")
        labels = np.asarray(phases)
        if labels.shape != shape:
            raise ValueError(f"fatigue: one phase per point {shape}, got {labels.shape}")
        groups = [(labels == phase, law) for phase, law in criterion.items()]
    else:
        groups = [(np.ones(shape, dtype=bool), criterion)]
    life = None
    for mask, law in groups:
        law = criterion_from_config(law) if isinstance(law, dict) else law
        if not hasattr(law, "equivalent") or not hasattr(law, "limit"):
            raise TypeError(
                "fatigue: a criterion (Crossland, Sines, DangVan, Findley, Matake, FiniteLife, "
                "SmithWatsonTopper, FatemiSocie, BrownMiller)"
            )
        if not mask.any():
            continue
        of_strain = getattr(law, "needs_strain", False)
        if of_strain and strain is None:
            raise ValueError(f"fatigue: the criterion {law.name} reads the strains too")
        judged = (strain[:, mask], stress[:, mask]) if of_strain else (stress[:, mask],)
        equivalent[mask] = law.equivalent(*judged)
        utilization[mask] = equivalent[mask] / law.limit
        if isinstance(law, FiniteLife) or of_strain:
            if life is None:
                life = np.full(shape, np.nan)
            life[mask] = law.life(*judged)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != shape:
            raise ValueError(f"fatigue: one weight per point {shape}, got {weights.shape}")
    count = stress.shape[0]
    return FatigueResult(
        equivalent=equivalent,
        utilization=utilization,
        amplitude=amplitude,
        hydrostatic_max=hydro.max(axis=0),
        hydrostatic_mean=0.5 * (hydro.max(axis=0) + hydro.min(axis=0)),
        times=np.arange(count, dtype=float) if times is None else np.asarray(times, dtype=float),
        weights=weights,
        support=support,
        life=life,
    )


def _read_over_balls(stress, strain, distance, support, phases):
    """The histories of stress (and of strain) of the points averaged over the balls of the
    volume method of ``distance`` (:func:`~morphogen.homogenization.critical_distance.
    mean_of_support`)."""
    from morphogen.homogenization.critical_distance import distance_from_config, mean_of_support

    distance = distance_from_config(distance)
    if support is None:
        raise ValueError(
            "fatigue: a critical distance reads the geometry of the points (support: a voxel "
            "image or a mesh)"
        )
    spatial = stress.shape[1:-1]
    expected = (
        tuple(np.shape(support.data)) if hasattr(support, "spacing")
        else (len(support.elements),) if hasattr(support, "elements") else None
    )  # fmt: skip
    if expected is not None and spatial != expected:
        raise ValueError(f"fatigue: one stress per point of the support {expected}, got {spatial}")
    stress = mean_of_support(stress, distance, support, phases)
    if strain is not None:
        strain = mean_of_support(strain, distance, support, phases)
    return stress, strain


def _fatigue_of_the_solid(stress, criterion, phases, weights, times, support,
                          strain=None) -> FatigueResult:  # fmt: skip
    """:func:`fatigue` for points some of which have no stress (NaN: the voxels of the
    pores of an image): the others are judged, and these are left out of every field."""
    shape = stress.shape[1:-1]
    solid = ~np.isnan(stress).any(axis=(0, -1))
    if not solid.any():
        raise ValueError("fatigue: stresses that are not finite")
    labels = None if phases is None else np.asarray(phases)
    if labels is not None and labels.shape != shape:
        raise ValueError(f"fatigue: one phase per point {shape}, got {labels.shape}")
    if weights is not None and np.shape(weights) != shape:
        raise ValueError(f"fatigue: one weight per point {shape}, got {np.shape(weights)}")
    part = fatigue(
        stress[:, solid],
        criterion,
        phases=None if labels is None else labels[solid],
        times=times,
        strain=None if strain is None else strain[:, solid],
    )

    def whole(values):
        out = np.full(shape, np.nan)
        out[solid] = values
        return out

    return FatigueResult(
        equivalent=whole(part.equivalent),
        utilization=whole(part.utilization),
        amplitude=whole(part.amplitude),
        hydrostatic_max=whole(part.hydrostatic_max),
        hydrostatic_mean=whole(part.hydrostatic_mean),
        times=part.times,
        weights=None if weights is None else np.asarray(weights, dtype=float),
        support=support,
        life=None if part.life is None else whole(part.life),
    )


def path_fatigue(result, criterion, *, cycle=None, distance=None) -> FatigueResult:
    """The fatigue of the points of a cell along a cycle of a loading path: ``result``, a
    :class:`~morphogen.homogenization.paths.PathResult` that kept its fields at the
    steps of the cycle (``fields="steps"``); ``criterion``: as for :func:`fatigue`, the
    phases being those of the support of the fields; ``cycle``: the times of its start
    and of its end (by default the whole path); ``distance``: a critical distance, its
    volume method reading the fields over balls (:func:`fatigue`). The stresses are those
    of the fields (Cauchy's in finite strains), the strains too for the criteria of strain
    (tensor components; logarithmic in finite strains)."""
    times = np.array(sorted(result.fields))
    if cycle is not None:
        start, end = (float(v) for v in cycle)
        if not start < end:
            raise ValueError("fatigue: a cycle from a time to a later one")
        slack = 1e-9 * max(abs(start), abs(end), 1.0)
        times = times[(times >= start - slack) & (times <= end + slack)]
    times = np.array([t for t in times if "stress" in result.fields[t]])
    if times.size < 2:
        raise ValueError(
            "fatigue: the stress fields of two steps of the cycle at least (run the path "
            "with fields='steps')"
        )
    history = np.stack([np.asarray(result.fields[t]["stress"], dtype=float) for t in times])
    strain = None
    if all("strain" in result.fields[t] for t in times):
        strain = np.stack([np.asarray(result.fields[t]["strain"], dtype=float) for t in times])
    support = result.support
    phases = weights = None
    if support is not None and hasattr(support, "volumes"):  # a mesh
        phases, weights = np.asarray(support.phase), np.abs(support.volumes())
    elif support is not None and hasattr(support, "data"):  # an image
        phases = np.asarray(support.data)
    if phases is not None and phases.shape != history.shape[1:-1]:
        phases = weights = None
    return fatigue(history, criterion, phases=phases, weights=weights, times=times,
                   support=support, strain=strain, distance=distance)  # fmt: skip
