"""Scatter of the stiffness of a finite number of grains, and the textures of a given
stiffness.

**The scatter.** A part of ``N`` grains has not the stiffness of its texture: its ``N``
orientations are one draw of it. An estimate ``C(w)`` of an aggregate (``w_i`` the share of
the orientation ``i``) answers to a small share of one more grain of the orientation ``i`` by
its influence function

    I_i = lim_(e -> 0) (C((1 - e) w + e delta_i) - C(w)) / e,   sum_i w_i I_i = 0,

and the estimates of aggregates of ``N`` grains of the same volume, their orientations drawn
independently, have to the first order the covariance (the delta method)

    Cov(C) = (1 / N) sum_i w_i I_i (x) I_i;

for grains of volumes ``v``, ``N`` is their effective number ``(sum v)^2 / sum v^2``
(:func:`effective_grains`), and the scatter of a property ``q(C)`` is that of ``dq/dC : I_i``.
The influences are (Mandel's notation)

* of Voigt's mean ``C = <C_i>``: ``C_i - C``; the covariance is then exact for any ``N``;
* of Reuss's ``C = <S_i>^-1``: ``-C (S_i - S) C``; of Hill's, the mean of the two;
* of the self-consistent scheme (:func:`~morphogen.homogenization.polycrystal.self_consistent`),
  the root of ``sum_i w_i T_i(C) = 0``, ``T_i = (C_i - C) (1 + P(C) (C_i - C))^-1``:
  ``-J^-1 T_i``, ``J`` the derivative of the sum with respect to ``C`` (implicit
  differentiation; ``J`` by central differences over the 21 components).

The scatter of the self-consistent estimate is not between those of the bounds: for copper
without texture, ``C_11`` varies from one part of 60 grains to another with a standard
deviation of 2.48 GPa, against 2.36 for Voigt's mean and 2.19 for Reuss's.

**Uncertain textures and crystals** (:func:`product_covariance`). A property ``c_r = sum_i a_i
p_ri`` linear in the shares ``a`` and in the properties ``p_r`` of the orientations, the two
independent and uncertain (means ``m``, covariances ``S``), has exactly

    Cov(c_r, c_s) = m_pr . S_a m_ps + m_a . S_p^(rs) m_a + tr(S_p^(rs)^T S_a),

the covariance of the products of independent variables (Goodman 1960; used for the
textures of polycrystals by Acar & Sundararaghavan 2017); with the covariance
``(diag(w) - w w^T) / N`` of the shares of ``N`` grains drawn (:func:`sampling_covariance`) and
certain crystals it is that of Voigt's mean above.

**The textures of a given stiffness.** Voigt's means of all textures are the convex hull of
the stiffnesses of the orientations (the property closures of Adams et al. 2001;
:func:`texture_closure` for two components), and the best texture for a linear objective
under linear bounds is a linear program, whose solutions need no more orientations than
there are bounds and one. :func:`design_texture` takes any estimate above, any property and
bounds held by the means, or by a share of the parts of ``N`` grains (the mean less ``beta``
standard deviations, ``beta`` the normal quantile of that share): a sequence of linear
programs on the influences, in a trust region on the shares. The standard deviation ``s``
has an infinite slope at the single crystals, where it vanishes: the programs take
``sqrt(s^2 + d^2)``, ``d`` a tenth, a hundredth, then a thousandth of the property (of the
bound or of what one orientation makes of the property where they are larger).

Limits: orientations independent of one another and of the sizes of the grains (no clusters
of close orientations); the first order in ``1 / N`` (``N`` above some tens of grains); the
estimates know nothing of the arrangement of the grains, which adds a scatter of its own.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtri

from morphogen.homogenization.polycrystal import (
    _compliance_to_mandel,
    from_mandel,
    polarization_tensor,
    self_consistent,
    to_mandel,
)

log = logging.getLogger("morphogen")

#: The estimates of the stiffness of an aggregate
SCHEMES = ("voigt", "reuss", "hill", "self-consistent")
#: What a missed bound costs in the programs of :func:`design_texture`, in the scales of the
#: objective and of the bound: more than any gain that it allows
PENALTY = 1e4
_UPPER = np.triu_indices(6)


def effective_grains(volumes) -> float:
    """The number of grains of one volume whose mean scatters as that of grains of these
    ``volumes``: ``(sum v)^2 / sum v^2``."""
    v = np.asarray(volumes, dtype=float).ravel()
    if not len(v) or np.any(v < 0.0) or not v.sum() > 0.0:
        raise ValueError("effective_grains: volumes, none negative")
    return float(v.sum() ** 2 / (v @ v))


def sampling_covariance(weights, grains: float) -> np.ndarray:
    """The covariance of the shares of the orientations among ``grains`` grains of one volume
    drawn with the probabilities ``weights``: ``(diag(w) - w w^T) / N``."""
    w = _shares(weights, None)
    return (np.diag(w) - np.outer(w, w)) / float(grains)


def product_covariance(mean_a, cov_a, mean_p, cov_p=None) -> np.ndarray:
    """The covariance (k x k) of the products ``c_r = sum_i a_i p_ri``, ``a`` (n) and ``p``
    (k x n) independent of each other, of any law: ``mean_a`` (n), ``cov_a`` (n x n),
    ``mean_p`` (k x n), ``cov_p`` (k x k x n x n: ``Cov(p_ri, p_sj)``; None: certain). See
    the module."""
    a, sa = np.asarray(mean_a, dtype=float), np.asarray(cov_a, dtype=float)
    p = np.atleast_2d(np.asarray(mean_p, dtype=float))
    n = len(a)
    if sa.shape != (n, n) or p.shape[1] != n:
        raise ValueError("product_covariance: mean_a (n), cov_a (n, n), mean_p (k, n)")
    out = p @ sa @ p.T
    if cov_p is not None:
        sp = np.asarray(cov_p, dtype=float)
        if sp.shape != (len(p), len(p), n, n):
            raise ValueError("product_covariance: cov_p (k, k, n, n)")
        out = out + np.einsum("rsij,i,j->rs", sp, a, a) + np.einsum("rsij,ij->rs", sp, sa)
    return out


def _shares(weights, n: int | None) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, dtype=float).ravel()
    if (n is not None and len(w) != n) or np.any(w < 0.0) or not w.sum() > 0.0:
        raise ValueError("weights: one per orientation, none negative")
    return w / w.sum()


# -- the properties --------------------------------------------------------------------------


def property_of(stiffness, name: str | Callable) -> float:
    """A property of a stiffness (6 x 6, Voigt): ``"C11"`` ... ``"C66"``, an engineering
    constant (``"E1"``, ``"nu12"``, ``"G23"`` ...), ``"K"`` or ``"G"`` (of the nearest
    isotropic stiffness), or a function of the matrix."""
    c = np.asarray(stiffness, dtype=float)
    if callable(name):
        return float(name(c))
    if len(name) == 3 and name[0] == "C" and name[1:].isdigit():
        i, j = int(name[1]) - 1, int(name[2]) - 1
        if 0 <= i < 6 and 0 <= j < 6:
            return float(c[i, j])
    if name in ("K", "G"):
        from morphogen.homogenization.apparent import isotropic_projection

        return float(isotropic_projection(c)[0 if name == "K" else 1])
    from morphogen.homogenization.postprocess import engineering_constants

    constants = engineering_constants(c)
    if name not in constants:
        raise ValueError(f"property: 'C11' ... 'C66', 'K', 'G' or one of {sorted(constants)}")
    return float(constants[name])


def _gradient(stiffness: np.ndarray, name) -> np.ndarray:
    """``dq/dC`` by central differences, such that ``dq = sum(gradient * dC)`` for a
    symmetric ``dC``."""
    c = np.asarray(stiffness, dtype=float)
    h = 1e-5 * float(np.abs(c).max())
    g = np.zeros((6, 6))
    for i, j in zip(*_UPPER, strict=True):
        d = np.zeros((6, 6))
        d[i, j] = d[j, i] = h
        slope = (property_of(c + d, name) - property_of(c - d, name)) / (2.0 * h)
        g[i, j] += 0.5 * slope
        g[j, i] += 0.5 * slope
    return g


# -- the influences --------------------------------------------------------------------------


@dataclass(frozen=True)
class TextureScatter:
    """The stiffness of a texture (6 x 6, Voigt) by an estimate, and what one grain changes
    in it: the ``influences`` of the orientations (n x 6 x 6) and their ``weights`` (see
    the module)."""

    scheme: str
    stiffness: np.ndarray
    influences: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)

    def std(self, grains: float) -> np.ndarray:
        """The standard deviations (6 x 6) of the stiffnesses of parts of ``grains`` grains."""
        v = np.einsum("n,nij->ij", self.weights, self.influences**2)
        return np.sqrt(v / float(grains))

    def covariance(self, grains: float) -> np.ndarray:
        """The covariances ``Cov(C_ij, C_kl)`` (6 x 6 x 6 x 6) for ``grains`` grains."""
        i = self.influences
        return np.einsum("n,nij,nkl->ijkl", self.weights, i, i, optimize=True) / float(grains)

    def property(self, name: str | Callable) -> tuple[float, float]:
        """A property (:func:`property_of`) of the texture, and the standard deviation that
        one grain would give it: divide it by the square root of the number of grains."""
        slope = np.einsum("ij,nij->n", _gradient(self.stiffness, name), self.influences)
        return property_of(self.stiffness, name), math.sqrt(float(self.weights @ slope**2))

    def grains_for(self, name: str | Callable, error: float) -> float:
        """The number of grains whose property has the relative standard deviation ``error``."""
        value, one = self.property(name)
        if not error > 0.0:
            raise ValueError("error: a positive relative standard deviation")
        return (one / (abs(value) * float(error))) ** 2


def texture_scatter(stiffnesses, weights=None, *, scheme: str = "self-consistent",
                    aspect: float = 1.0, axis: int = 2,
                    nodes: tuple[int, int] = (16, 64)) -> TextureScatter:  # fmt: skip
    """The stiffness of a texture and the influences of its orientations.

    ``stiffnesses``: of the orientations (n x 6 x 6, Voigt, in the axes of the sample;
    :func:`~morphogen.homogenization.materials.rotate_stiffness`,
    :func:`~morphogen.homogenization.polycrystal.texture_stiffnesses`), ``weights`` their
    shares; ``scheme``: one of :data:`SCHEMES`; ``aspect``, ``axis``, ``nodes``: of the grains
    of the self-consistent scheme."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme: one of {', '.join(SCHEMES)}")
    c = np.asarray(stiffnesses, dtype=float).reshape(-1, 6, 6)
    w = _shares(weights, len(c))
    cm = to_mandel(c)
    if scheme == "self-consistent":
        used = w > 0.0
        found = self_consistent(c[used], w[used], aspect=aspect, axis=axis, nodes=nodes)
        mean = to_mandel(found.stiffness)
        influence = _self_consistent_influences(cm, w, mean, aspect, axis, nodes)
    else:
        voigt = np.einsum("n,nij->ij", w, cm)
        mean, influence = voigt, cm - voigt
        if scheme != "voigt":
            s = np.linalg.inv(cm)
            reuss = np.linalg.inv(np.einsum("n,nij->ij", w, s))
            lower = reuss - reuss @ s @ reuss
            if scheme == "reuss":
                mean, influence = reuss, lower
            else:
                mean, influence = 0.5 * (voigt + reuss), 0.5 * (influence + lower)
    influence = 0.5 * (influence + np.swapaxes(influence, -1, -2))
    return TextureScatter(scheme, from_mandel(mean), from_mandel(influence), w)


def _polarizabilities(cm, mean, aspect, axis, nodes) -> np.ndarray:
    """``T_i = (C_i - C) (1 + P(C) (C_i - C))^-1`` (Mandel), of every orientation."""
    p = _compliance_to_mandel(
        polarization_tensor(from_mandel(mean), aspect, axis=axis, nodes=nodes)
    )
    d = cm - mean
    return d @ np.linalg.inv(np.eye(6) + p @ d)


def _self_consistent_influences(cm, w, mean, aspect, axis, nodes) -> np.ndarray:
    used = w > 0.0
    step = 1e-5 * float(np.abs(mean).max())
    jacobian = np.empty((21, 21))
    for q, (i, j) in enumerate(zip(*_UPPER, strict=True)):
        d = np.zeros((6, 6))
        d[i, j] = d[j, i] = step
        up, down = (
            np.einsum("n,nij->ij", w[used],
                      _polarizabilities(cm[used], mean + s * d, aspect, axis, nodes))
            for s in (1.0, -1.0)
        )  # fmt: skip
        jacobian[:, q] = (up - down)[_UPPER] / (2.0 * step)
    t = _polarizabilities(cm, mean, aspect, axis, nodes)
    x = np.linalg.solve(jacobian, -t[:, _UPPER[0], _UPPER[1]].T).T
    out = np.empty_like(cm)
    out[:, _UPPER[0], _UPPER[1]] = x
    out[:, _UPPER[1], _UPPER[0]] = x
    return out


# -- the textures of a given stiffness -------------------------------------------------------


def texture_closure(stiffnesses, first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    """The region that two components of Voigt's mean (``"C11"``, ``"C44"`` ...) reach over
    all the textures of the orientations ``stiffnesses`` (n x 6 x 6): the corners of their
    convex hull (m x 2, counterclockwise) and the orientations of these corners."""
    from scipy.spatial import ConvexHull

    c = np.asarray(stiffnesses, dtype=float).reshape(-1, 6, 6)
    for name in (first, second):
        if not (len(name) == 3 and name[0] == "C" and name[1:].isdigit()):
            raise ValueError("texture_closure: components 'C11' ... 'C66'")
    points = np.array([[property_of(x, first), property_of(x, second)] for x in c])
    middle = points.mean(axis=0)
    _, spread, along = np.linalg.svd(points - middle, full_matrices=False)
    if spread[-1] <= 1e-9 * max(np.abs(points).max() * math.sqrt(len(points)), 1e-300):
        # the crystal ties the two components, such as C12 and C66 of a cubic one: a segment
        reach = (points - middle) @ along[0]
        ends = np.unique([int(np.argmin(reach)), int(np.argmax(reach))])
        return points[ends], ends
    hull = ConvexHull(points)
    return points[hull.vertices], hull.vertices


@dataclass(frozen=True)
class TextureDesign:
    """A texture found: the ``shares`` of the components, the ``weights`` of the
    orientations, its stiffness and scatter, the ``value`` of the objective, the properties
    bounded with their mean and the standard deviation of parts of ``grains`` grains,
    whether the bounds are ``feasible``, and the number of linear programs."""

    shares: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)
    scatter: TextureScatter = field(repr=False)
    value: float
    properties: dict
    feasible: bool
    programs: int

    @property
    def stiffness(self) -> np.ndarray:
        return self.scatter.stiffness


def design_texture(stiffnesses, objective: str | Callable, bounds: Mapping | None = None, *,
                   maximize: bool = True, components=None, scheme: str = "self-consistent",
                   grains: float | None = None, failure: float = 0.01, start=None,
                   aspect: float = 1.0, axis: int = 2, nodes: tuple[int, int] = (8, 32),
                   max_programs: int = 300, tol: float = 1e-6) -> TextureDesign:  # fmt: skip
    """The texture whose ``objective`` (a property of :func:`property_of`) is the largest, or
    the smallest, under ``bounds`` (``{property: (low, high)}``, None for no bound).

    ``stiffnesses``: of the orientations allowed (n x 6 x 6); ``components``: (m x n), the
    weights of the orientations in each component to mix (a fibre, the variants of a symmetry
    of the sample), default the orientations themselves. ``scheme``: see
    :func:`texture_scatter`. ``grains``: each bound is then missed by a share ``failure`` of
    the parts of so many grains, otherwise it is that of the mean. ``start``: the shares to
    start from (default: equal). ``max_programs``: the linear programs of each of the three
    stages (of the only one without ``grains``); a warning tells when a bound is still missed
    after them. A local optimum for the nonlinear estimates; the optimum for Voigt's mean and
    its components without ``grains``."""
    c = np.asarray(stiffnesses, dtype=float).reshape(-1, 6, 6)
    mix = np.eye(len(c)) if components is None else np.atleast_2d(np.asarray(components, float))
    if mix.shape[1] != len(c) or np.any(mix < 0.0) or np.any(mix.sum(axis=1) <= 0.0):
        raise ValueError("components: (m, n), the weights of the n orientations in each")
    mix = mix / mix.sum(axis=1, keepdims=True)
    if not 0.0 < failure < 0.5:
        raise ValueError("failure: a share between 0 and 0.5")
    if grains is not None and not grains > 0.0:
        raise ValueError("grains: a positive number")
    beta = 0.0 if grains is None else -float(ndtri(failure)) / math.sqrt(float(grains))
    limits = [
        (name, sign, float(b))
        for name, pair in (bounds or {}).items()
        for sign, b in ((1.0, pair[0]), (-1.0, pair[1]))
        if b is not None
    ]
    sense = 1.0 if maximize else -1.0
    options = dict(scheme=scheme, aspect=aspect, axis=axis, nodes=nodes)

    def influences(law, name):
        return np.einsum("ij,nij->n", _gradient(law.stiffness, name), law.influences)

    def state(x, soft):
        """The estimate, the objective and the margins at the shares ``x``, with their
        derivatives by the share of each component, and the margins that are not softened."""
        law = texture_scatter(c, x @ mix, **options)
        w, pull = law.weights, influences(law, objective)
        value = property_of(law.stiffness, objective)
        margins, slopes = np.empty(len(limits)), np.empty((len(limits), len(mix)))
        kept = np.empty(len(limits))
        for k, (name, sign, b) in enumerate(limits):
            i = influences(law, name)
            q, variance = property_of(law.stiffness, name), float(w @ i**2)
            # (a property near zero, such as a coupling: what one orientation makes of it)
            scale = max(abs(b), abs(q), float(np.abs(i).max()), 1e-300)
            sd = math.sqrt(variance + (soft * scale) ** 2)
            margins[k] = (sign * (q - b) - beta * sd) / scale
            kept[k] = (sign * (q - b) - beta * math.sqrt(variance)) / scale
            slopes[k] = mix @ (sign * i) / scale
            if beta and i.any():
                # the derivative of the variance: that of the influences too, which is the
                # derivative of all of them along the shares w i (a second derivative of q)
                e = 1e-4 / float(np.abs(i).max())
                up, down = (influences(texture_scatter(c, w * (1.0 + s * i), **options), name)
                            for s in (e, -e))  # fmt: skip
                gain = i**2 + variance + (up - down) / e
                slopes[k] -= beta * (mix @ gain) / (2.0 * sd * scale)
        return law, value, sense * (mix @ pull), margins, slopes, kept

    m, k = len(mix), len(limits)
    x = _shares(start, m)
    programs = 0
    for soft in (0.1, 0.01, 1e-3) if beta else (0.0,):
        now = state(x, soft)
        unit = max(abs(now[1]), float(np.abs(now[2]).max()), 1e-300)

        radius, tried = 2.0, 0
        while tried < int(max_programs) and radius > tol:
            tried += 1
            # the shares x + u - v, a slack for each bound
            _, _, pull, margins, slopes, _ = now
            cost = np.r_[-pull / unit, pull / unit, np.full(k, PENALTY)]
            rows = np.block(
                [[np.ones((1, 2 * m)), np.zeros((1, k))], [-slopes, slopes, -np.eye(k)]]
            )
            r = linprog(cost, A_ub=rows, b_ub=np.r_[radius, margins],
                        A_eq=np.r_[np.ones(m), -np.ones(m), np.zeros(k)][None], b_eq=[0.0],
                        bounds=[(0.0, None)] * m + [(0.0, v) for v in x] + [(0.0, None)] * k,
                        method="highs")  # fmt: skip
            if r.status != 0:
                break
            # a step is judged by what its bounds are worth to the objective (the prices of the
            # program): the cost of the slacks would refuse the steps along a curved bound
            price = -2.0 * float(np.min(r.ineqlin.marginals[1:], initial=0.0))
            price = min(max(price, 10.0), PENALTY)

            def merit(value, margins, unit=unit, price=price):
                return sense * value / unit - price * float(np.maximum(-margins, 0.0).sum())

            step = r.x[:m] - r.x[m : 2 * m]
            less = float(np.maximum(-margins, 0.0).sum() - r.x[2 * m :].sum())
            foreseen = float(pull @ step) / unit + price * less
            if foreseen < 0.01 * tol:
                break
            trial = np.maximum(x + step, 0.0)
            trial[trial < 1e-12] = 0.0
            trial /= trial.sum()
            found = state(trial, soft)
            gain = merit(found[1], found[3]) - merit(now[1], margins)
            if gain > 0.1 * foreseen:
                x, now = trial, found
            if gain > 0.75 * foreseen:
                radius = min(2.0, 2.0 * radius)
            elif gain < 0.25 * foreseen:
                radius *= 0.25
        programs += tried
    law, value, *_, kept = now
    many = 1.0 if grains is None else math.sqrt(float(grains))
    properties = {}
    for name in dict.fromkeys(k for k, _, _ in limits):
        mean, one = law.property(name)
        properties[name] = (mean, one / many if grains is not None else 0.0)
    ok = bool(np.all(kept >= -1e-6))
    if not ok and tried >= int(max_programs):
        log.warning("design_texture: a bound is still missed by %.1e of its scale after %d "
                       "linear programs: raise max_programs", -kept.min(), tried)  # fmt: skip
    return TextureDesign(x, x @ mix, law, value, properties, ok, programs)


__all__ = [
    "SCHEMES",
    "TextureDesign",
    "TextureScatter",
    "design_texture",
    "effective_grains",
    "product_covariance",
    "property_of",
    "sampling_covariance",
    "texture_closure",
    "texture_scatter",
]
