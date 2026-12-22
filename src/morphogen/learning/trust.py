"""Trust in a learned law: the domain of its training strains and the guard of its points,
conformal bands of its stresses over whole paths, and the number of new evaluations from
which it costs less than the behaviour whose responses it learned.

* Held-out paths (:meth:`~morphogen.learning.data.Dataset.partition`): the validation
  paths choose the parameters kept (early stopping), so that their errors flatter the
  model; test paths, never seen by the training nor by its early stopping, give errors
  that do not, and calibration paths give its conformal band.
* :class:`Domain`: the box and the ellipsoid of the strains of the training paths (turned
  by the rotations of the training, with ``rotate``). The points of a learned law count
  the strains given to its model outside it, and the law warns, raises or keeps silent
  (``guard`` of :class:`~morphogen.learning.behaviour.LearnedBehaviour`).
* :func:`conformal_band`: split conformal prediction (Vovk, Gammerman & Shafer 2005; Lei,
  G'Sell, Rinaldo, Tibshirani & Wasserman 2018) of whole paths, the band ``± q s_c``
  about the stress components ``c`` of the model. A new path drawn as the calibration
  paths were lies within it, at all its points and in all its components, with a
  probability of at least its level: a marginal guarantee, on average over the
  calibration paths and the new one, and none for paths of another kind.
* :func:`break_even`: the number of new evaluations from which the model, the solutions
  of its data and its training included, costs less than solving each one.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from morphogen._jit import njit
from morphogen.learning.data import Dataset, _tensor
from morphogen.learning.training import _predicted, _symmetry, voigt_rotations

#: The share of the largest width (of the largest standard deviation) of the training
#: strains that the box (the ellipsoid) of a domain gives to the components (the
#: directions) that the data leave constant, and of the largest root mean square of the
#: stresses below which a stress component counts as unloaded (:func:`stress_scales`)
FLOOR = 1e-3
#: The excess above which the guard of a learned law counts a point outside its domain: the
#: round-off of the components that the data hold at zero passes, and the strains that
#: pass the farthest training strains by less than a thousandth of the box (of the radius)
TOLERANCE = 1e-3
#: The squares of the factors from the Voigt components of a strain (engineering shears)
#: to its Mandel components: an isotropic covariance adds ``c`` times these
_MANDEL = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


class DomainWarning(UserWarning):
    """A learned law evaluated outside the domain of its training strains."""


@njit(cache=True)
def _distance(gap, precision) -> float:
    """The Mahalanobis distance ``√(gapᵀ P gap)`` of a gap (6,) to the mean, ``P`` the
    inverse of the covariance (the same arithmetic for the radius and the excess: the
    farthest training point exactly on the ellipsoid)."""
    square = 0.0
    for i in range(6):
        row = 0.0
        for j in range(6):
            row += precision[i, j] * gap[j]
        square += gap[i] * row
    return math.sqrt(square) if square > 0.0 else 0.0


@njit(cache=True)
def _distances(e, mean, precision):
    """The Mahalanobis distances of strains ``e`` (n, 6) to ``mean``."""
    out = np.empty(e.shape[0])
    gap = np.empty(6)
    for p in range(e.shape[0]):
        for c in range(6):
            gap[c] = e[p, c] - mean[c]
        out[p] = _distance(gap, precision)
    return out


@njit(cache=True)
def _excess(strain, low, high, widths, mean, precision, radius, gap) -> float:
    """The excess of a strain (6,) over a domain (:meth:`Domain.excess`; ``gap``: room for
    its gap to the mean); NaN where it is not finite."""
    box, finite = 0.0, True
    for c in range(6):
        x = strain[c]
        finite = finite and math.isfinite(x)
        box = max(box, (low[c] - x) / widths[c], (x - high[c]) / widths[c])
        gap[c] = x - mean[c]
    return max(box, _distance(gap, precision) / radius - 1.0) if finite else np.nan


@njit(cache=True)
def _excesses(e, low, high, widths, mean, precision, radius):
    """The excesses of strains ``e`` (n, 6) over a domain."""
    out = np.empty(e.shape[0])
    gap = np.empty(6)
    for p in range(e.shape[0]):
        out[p] = _excess(e[p], low, high, widths, mean, precision, radius, gap)
    return out


@njit(cache=True)
def _outside(e, low, high, widths, mean, precision, radius, tolerance):
    """The number of strains ``e`` (n, 6) whose excess over a domain passes ``tolerance``
    (not those that are not finite), and the largest excess."""
    count, largest = 0, 0.0
    gap = np.empty(6)
    for p in range(e.shape[0]):
        x = _excess(e[p], low, high, widths, mean, precision, radius, gap)
        if x > tolerance:
            count += 1
            largest = max(largest, x)
    return count, largest


def _isotropic(e) -> tuple:
    """The box, the mean and the covariance of strains ``e`` (n, 6) turned by every
    rotation: the normal components between the least and the largest principal strains,
    the engineering shears within the largest difference of two principal strains of a
    point; the mean volumetric strain; the isotropic covariance of the variance of the
    volumetric strain ``v`` and of the mean square norm ``s`` of the deviator, ``var(v)
    δ_ij δ_kl + s/10 (δ_ik δ_jl + δ_il δ_jk - 2/3 δ_ij δ_kl)``."""
    t = _tensor(e, engineering=True)
    principal = np.linalg.eigvalsh(t)  # ascending
    spread = float((principal[:, 2] - principal[:, 0]).max())
    low = np.array([principal[:, 0].min()] * 3 + [-spread] * 3)
    high = np.array([principal[:, 2].max()] * 3 + [spread] * 3)
    v = np.trace(t, axis1=1, axis2=2) / 3.0
    deviator = t - v[:, None, None] * np.eye(3)
    s = float(np.mean(np.sum(deviator * deviator, axis=(1, 2))))
    variance = float(np.mean((v - v.mean()) ** 2))
    mean = np.array([v.mean()] * 3 + [0.0] * 3)
    covariance = np.zeros((6, 6))
    covariance[:3, :3] = variance - s / 15.0
    covariance[range(3), range(3)] = variance + 2.0 * s / 15.0
    covariance[range(3, 6), range(3, 6)] = 2.0 * s / 5.0
    return low, high, mean, covariance


def _regularized(covariance) -> np.ndarray:
    """A covariance of strains (6 x 6, Voigt) with the variance of :data:`FLOOR` times its
    largest standard deviation added in every direction (isotropically: in Mandel's
    components)."""
    root = np.sqrt(1.0 / _MANDEL)
    largest = float(np.linalg.eigvalsh(root[:, None] * covariance * root[None, :]).max())
    return covariance + (FLOOR**2) * largest * np.diag(_MANDEL)


@dataclass(frozen=True, eq=False)
class Domain:
    """The domain of the strains of the training paths of a learned law (Voigt components,
    engineering shears; in finite strains the Green-Lagrange strain), from
    :meth:`from_data`: the box ``[low, high]`` of each component and the ellipsoid of their
    ``mean`` ``m`` and ``covariance`` ``Σ`` whose Mahalanobis radius is that of the
    farthest training point, ``d(e) = √((e - m)ᵀ Σ⁻¹ (e - m)) ≤ radius``; ``symmetry``,
    the rotations of the training that turned the paths (``"none"``, ``"isotropic"`` or
    ``"cubic"``), and ``points``, the number of training points."""

    low: np.ndarray
    high: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    radius: float
    symmetry: str = "none"
    points: int = 0

    def __post_init__(self) -> None:
        for name, shape in (("low", (6,)), ("high", (6,)), ("mean", (6,)),
                            ("covariance", (6, 6))):  # fmt: skip
            value = np.array(getattr(self, name), dtype=float)
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError(f"domain: {name} of finite values, of shape {shape}")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "radius", float(self.radius))
        object.__setattr__(self, "points", int(self.points))
        widths = self.high - self.low
        if np.any(widths < 0.0) or not widths.max() > 0.0 or not self.radius > 0.0:
            raise ValueError("domain: low <= high, of some width, and a positive radius")
        object.__setattr__(self, "_widths", np.maximum(widths, FLOOR * widths.max()))
        object.__setattr__(self, "_precision", np.linalg.inv(self.covariance))

    @classmethod
    def from_data(cls, data, *, rotate=False) -> Domain:
        """The domain of the strains of ``data`` (a :class:`~morphogen.learning.data.
        Dataset`, or strains ..., 6). With ``rotate`` (that of
        :func:`~morphogen.learning.training.train`), that of the strains turned by the
        rotations of the training: ``"cubic"``, those of the 24 rotations of the cube;
        true or ``"isotropic"``, those of every rotation, exactly: the box of the normal
        components spans the least and the largest principal strains of the data, that of
        the engineering shears ± the largest difference of two principal strains of one
        point, the mean is the mean volumetric strain and the covariance the isotropic one
        of the same variance of the volumetric strain and mean square norm of the
        deviator, so that the distance of a strain to the mean depends on its invariants
        only. The covariance has the variance of a thousandth of its largest standard
        deviation (:data:`FLOOR`) added in every direction (isotropically, in Mandel's
        components): the directions that the data leave constant (a component never
        driven, the volumetric strain of isochoric paths) are thin, not missing."""
        e = np.asarray(data.strain if isinstance(data, Dataset) else data, dtype=float)
        if e.shape[-1:] != (6,) or e.size == 0 or not np.all(np.isfinite(e)):
            raise ValueError("domain: finite strains (..., 6)")
        e = e.reshape(-1, 6)
        points = e.shape[0]
        group = _symmetry(rotate)
        if isinstance(group, str):  # every rotation
            symmetry = "isotropic"
            low, high, mean, covariance = _isotropic(e)
        else:
            symmetry = "none"
            if group is not None:  # the rotations of the cube
                symmetry = "cubic"
                e = np.einsum("rij,nj->rni", voigt_rotations(group)[0], e).reshape(-1, 6)
            low, high, mean = e.min(axis=0), e.max(axis=0), e.mean(axis=0)
            gap = e - mean
            covariance = gap.T @ gap / e.shape[0]
        if not float((high - low).max()) > 0.0:
            raise ValueError("domain: strains that vary")
        covariance = _regularized(0.5 * (covariance + covariance.T))
        distance = _distances(np.ascontiguousarray(e), mean, np.linalg.inv(covariance))
        return cls(low, high, mean, covariance, float(distance.max()), symmetry, points)

    def excess(self, strains) -> np.ndarray:
        """How far strains (..., 6) lie outside the domain (...): zero inside; otherwise
        the larger of the excess over the box, the largest over the components of the
        distance outside ``[low_c, high_c]`` divided by the width ``high_c - low_c`` (at
        least :data:`FLOOR` times the largest width: a component that the data leave
        constant is that narrow, any strain of it far outside), and of the excess over the
        ellipsoid, ``d(e)/radius - 1`` (1: twice as far from the mean as the farthest
        training point, in the metric of their covariance); NaN where the strain is not
        finite."""
        e = np.asarray(strains, dtype=float)
        if e.shape[-1:] != (6,):
            raise ValueError("domain: strains (..., 6)")
        out = _excesses(np.ascontiguousarray(e.reshape(-1, 6)), self.low, self.high,
                        self._widths, self.mean, self._precision, self.radius)  # fmt: skip
        return out.reshape(e.shape[:-1])

    def contains(self, strains, margin: float = 0.0) -> np.ndarray:
        """Whether strains (..., 6) lie in the domain: their excess at most ``margin``."""
        return self.excess(strains) <= float(margin)

    def outside(self, strains, margin: float = 0.0) -> tuple[int, float]:
        """The number of the strains (..., 6) whose excess passes ``margin`` (not those
        that are not finite) and the largest excess: :meth:`excess` in one pass, as cheap
        for one point as for many (the guard of the learned points)."""
        e = np.ascontiguousarray(strains, dtype=float)
        if e.shape[-1:] != (6,):
            raise ValueError("domain: strains (..., 6)")
        return _outside(e.reshape(-1, 6), self.low, self.high, self._widths, self.mean,
                        self._precision, self.radius, float(margin))  # fmt: skip

    def to_dict(self) -> dict:
        """The domain as a mapping of lists and numbers (JSON; :meth:`from_dict`)."""
        return {"low": self.low.tolist(), "high": self.high.tolist(),
                "mean": self.mean.tolist(), "covariance": self.covariance.tolist(),
                "radius": self.radius, "symmetry": self.symmetry,
                "points": self.points}  # fmt: skip

    @classmethod
    def from_dict(cls, spec: dict) -> Domain:
        """The domain of a mapping of :meth:`to_dict`."""
        return cls(spec["low"], spec["high"], spec["mean"], spec["covariance"], spec["radius"],
                   spec.get("symmetry", "none"), spec.get("points", 0))  # fmt: skip


def stress_scales(data: Dataset) -> np.ndarray:
    """The scales of the stress components of a band (6,): the root mean square of each
    component over the paths of ``data``; a component that they leave unloaded, of a
    root mean square below :data:`FLOOR` times the largest (a stress-free component),
    takes the largest, its errors then measured against the stresses of the others."""
    rms = np.sqrt(np.mean(np.square(data.stress.reshape(-1, 6)), axis=0))
    largest = float(rms.max())
    if not largest > 0.0:
        raise ValueError("data: some stresses")
    return np.where(rms < FLOOR * largest, largest, rms)


def _scales(scales) -> np.ndarray:
    scales = np.array(scales, dtype=float).reshape(-1)
    if scales.shape != (6,) or not np.all((scales > 0.0) & np.isfinite(scales)):
        raise ValueError("band: six positive scales of the stress components")
    return scales


def path_scores(model, data: Dataset, scales) -> np.ndarray:
    """The nonconformity scores of the paths of ``data`` (paths): the largest, over the
    points of a path and the stress components ``c``, of ``|predicted - true|/scales_c``
    (a recurrent model runs each path from its natural state, as in
    :func:`~morphogen.learning.training.errors`); infinite where the model gives a stress
    that is not finite."""
    scales = _scales(scales)
    gap = np.abs(_predicted(model, data) - data.stress) / scales
    worst = gap.reshape(data.n_paths, -1).max(axis=1)
    return np.where(np.isfinite(worst), worst, np.inf)


@dataclass(frozen=True, eq=False)
class Band:
    """A conformal band of the stresses of a learned law (:func:`conformal_band`): its
    ``level``, the ``quantile`` of the ``scores`` of its ``n`` calibration paths
    (infinite when they are too few for the level) and the ``scales`` of the stress
    components (6,): a path lies within the band when its stresses are those of the model
    within ``± quantile · scales_c`` (:attr:`halfwidths`) at all its points and in all its
    components."""

    level: float
    quantile: float
    scales: np.ndarray
    n: int
    scores: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "level", float(self.level))
        object.__setattr__(self, "quantile", float(self.quantile))
        object.__setattr__(self, "scales", _scales(self.scales))
        object.__setattr__(self, "n", int(self.n))
        object.__setattr__(self, "scores", np.array(self.scores, dtype=float).reshape(-1))
        if not 0.0 < self.level < 1.0 or not self.quantile >= 0.0:
            raise ValueError("band: a level between 0 and 1 and a nonnegative quantile")

    @property
    def halfwidths(self) -> np.ndarray:
        """The half widths of the band in the stress components (6,; the units of the
        stresses): ``quantile · scales``."""
        return self.quantile * self.scales

    def covers(self, model, data: Dataset) -> float:
        """The fraction of the paths of ``data`` that lie entirely within the band of the
        stresses of ``model`` (that of the band): the empirical coverage of the band."""
        return float(np.mean(path_scores(model, data, self.scales) <= self.quantile))

    def to_dict(self) -> dict:
        """The band as a mapping of lists and numbers (JSON; :meth:`from_dict`), with its
        half widths."""
        return {"level": self.level, "quantile": self.quantile, "n": self.n,
                "scales": self.scales.tolist(), "halfwidths": self.halfwidths.tolist(),
                "scores": self.scores.tolist()}  # fmt: skip

    @classmethod
    def from_dict(cls, spec: dict) -> Band:
        """The band of a mapping of :meth:`to_dict`."""
        return cls(spec["level"], spec["quantile"], spec["scales"], spec["n"], spec["scores"])


def conformal_band(model, calibration: Dataset, level: float = 0.9, scales=None) -> Band:
    """The conformal band at ``level`` of the stresses of ``model`` from the paths of
    ``calibration`` (split conformal prediction: Vovk, Gammerman & Shafer 2005; Lei et al.
    2018). The score of a path is the largest, over its points and the stress components
    ``c``, of ``|predicted - true|/scale_c`` (:func:`path_scores`), so that the band holds
    over a whole path at once; its quantile is the ``k``-th smallest of the ``n`` scores,
    ``k = ⌈(n + 1) level⌉``, infinite when ``k > n``: fewer than ``level/(1 - level)``
    paths (9 for 0.9, 19 for 0.95), which a warning says. If the calibration paths and a
    new path are exchangeable (drawn by the same random generator, none of them seen by
    the training of the model), the new path lies within ``± quantile · scale_c`` of the
    stresses of the model, at all its points and in all its components, with a
    probability of at least ``level`` (and below ``level + 1/(n + 1)`` for scores without
    ties). The guarantee is marginal: on average over the calibration paths and the new
    one, not for each set of calibration paths, and it says nothing of paths of another
    kind (other amplitudes, components or histories). ``scales``: those of the components
    (6,), by default :func:`stress_scales` of the calibration paths (which then enter the
    scores of all the paths: the guarantee holds up to their small dependence on the
    calibration paths; scales fixed beforehand, such as those of the training paths that
    :func:`~morphogen.learning.run.learn` takes, keep it exact)."""
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"band: a level between 0 and 1, got {level}")
    scales = stress_scales(calibration) if scales is None else _scales(scales)
    scores = path_scores(model, calibration, scales)
    n = scores.size
    k = math.ceil((n + 1) * float(level) - 1e-9)
    if k > n:
        warnings.warn(f"conformal band: {n} calibration paths give no finite band at the level "
                      f"{level} (at least {math.ceil(level / (1.0 - level) - 1e-9)} needed)",
                      stacklevel=2)  # fmt: skip
        quantile = math.inf
    else:
        quantile = float(np.sort(scores)[k - 1])
    return Band(level, quantile, scales, n, scores)


def break_even(*, samples: int, solve: float, train: float, infer: float) -> float:
    """The number of new evaluations ``N*`` beyond which a surrogate costs less than
    solving each of them: its data are ``samples`` paths solved in ``solve`` seconds each,
    its training takes ``train`` seconds and each of its evaluations ``infer`` seconds, so
    that ``N`` evaluations cost ``samples · solve + train + N · infer`` against ``N ·
    solve``, and ``N* = (samples · solve + train)/(solve - infer)``; infinite when
    ``infer >= solve`` (the surrogate never pays off)."""
    samples, solve, train, infer = int(samples), float(solve), float(train), float(infer)
    if samples < 0 or not min(solve, train, infer) >= 0.0:
        raise ValueError("break_even: nonnegative samples and times")
    if infer >= solve:
        return math.inf
    return (samples * solve + train) / (solve - infer)
