"""Checks of the hypothesis of a Boolean model on the capacities of an image (Jeulin 2021,
§6.8): properties that its Choquet capacity must have, which can only reject the
hypothesis, never prove it, and which give no p-value.

A Boolean model of intensity ``θ`` and primary grain ``A'`` leaves a compact set ``K``
outside its grains with the probability ``Q(K) = P(K ⊂ A^c) = exp(-θ E μ(A' ⊕ Ǩ))``
(Jeulin 2021, Eq. 6.3), ``q = Q({x})`` the fraction of the complement. The book tests the
hypothesis by three families of properties of ``Q`` (§6.8, pp. 178–180), and by a fourth
it states on p. 169:

* **Convex grains** (§6.8.1, "certainly the most popular test"): for convex ``A'`` and
  ``K``, ``-log Q(λK)`` is a polynomial in ``λ`` of the degree of ``K`` (Steiner): 1 for
  segments, 2 for discs and squares, 3 for balls and cubes, whose coefficients are mixed
  volumes of the grain and ``K``, non-negative, and whose value at 0 is ``-log q``. For
  isotropic grains the coefficients are ``θ`` times the mean Minkowski functionals of the
  grain, the same for every ``K`` (Eq. 11.152 in the plane):
  ``-log Q(K) = θ V̄ + θ S̄ M(K)/4π + θ M̄ S(K)/4π + θ V(K)`` in space and
  ``-log Q(K) = θ Ā + θ L̄ L(K)/2π + θ A(K)`` in the plane, so that segments, balls and
  cubes give the same ``θ S̄`` (``θ L̄``), and Miles' formulas give the density of the
  Euler characteristic from them (Eq. 6.16 in the plane; in space Eq. 6.18, and Eq. 6.17
  for the sections, which needs no ``θ``, the coefficient that the capacities give worst:
  "sensitive to noise", p. 172).
* **Asymptotic** (§6.8.2, Eq. 6.22): for sizes much larger than the grains, ``-log Q(λK)``
  tends to ``θ μ(λK)`` whatever their shape. On an image, ``Q`` is then too small to be
  measured (Boolean spheres at 0.3: ``Q ≈ 10⁻¹⁰`` at three radii), so the check is made
  at the sizes measured, under convexity: the coefficients of balls and of cubes.
* **Infinite divisibility** (§6.8.3, Matheron): ``Q(l)`` is convex for any stationary set
  (Eq. 6.25), ``log Q(l)`` for a Boolean model; on points, ``q Q(h + h') ≥ Q(h) Q(h')``
  (6.26), ``q Q(h₁, h₂) ≥ Q(h₁) Q(h₂)`` (6.27) and ``q³ Q(h₁, h₂) ≤ Q(h₁) Q(h₂) Q(h₂ - h₁)``
  (6.28), ``Q(h₁, h₂)`` that of the triplet ``{0, h₁, h₂}``.
* **No negative correlation** (p. 169): ``Q(x₁, ..., x_m) ≥ q^m`` whatever the grains,
  here for pairs (``Q(h) ≥ q²``) and triplets.

Each check is a set of equalities or inequalities between estimates of ``Q`` on the
image: segments along its axes, digital balls (discs in a section) and cubes (squares),
pairs and triplets of points. In an image that is not periodic, every term of a check is
estimated on the same anchors, those of its largest configuration of points (a family of
sizes on those of its largest member), so that their errors cancel as they should.

The book allows no probability of rejection, and none is computed. But an image gives
estimates, and the properties hold only up to their noise. Each check reports its worst
point and its standard error, by the block jackknife (Künsch 1989: the anchors of the
probes in ``m`` blocks of the image, one left out in turn, every statistic, fits
included, computed again). It fails when it departs from the property by more than a
tolerance plus an allowance:

* **Tolerance:** the quantile of Student's law of ``m - 1`` degrees of freedom that the
  worst of its ``n`` points would exceed by noise alone with the probability
  ``false_alarm / n`` (Bonferroni's bound). A Boolean image fails each check by its noise
  at most once in a thousand by default: 3.7 errors for one point of a volume, 5.1 for
  its 75 triplets. Where the property is an equality (beyond the range of the
  correlations, most inequalities are), its points scatter both ways, and their worst
  reaches 3 errors one time in ten.
* **Allowance:** for what the lattice changes. Digital balls and cubes are not the convex
  sets of the Steiner formula: their convex hulls are, whose Minkowski functionals the fits
  use, and the translates of a grain over their points leave dents between them. Hence
  ``rtol`` of the scale of the check (5 %). The Euler density of an image is a biased
  estimate (Jeulin 2021, p. 172), hence ``euler_rtol`` of ``q θ`` (25 %). Segments, pairs
  and triplets are exact on the lattice: for a convex grain, each translate by one step
  along a segment adds the same measure, so ``-log Q`` of digital segments is linear in
  their number of points, and their checks have no allowance.

The verdict is the widest class of models rejected: stationary sets, Boolean models,
Boolean models of convex grains, of isotropic convex grains.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from morphogen.analysis.basic import indicator
from morphogen.image import VoxelImage

#: The classes of models within which each check must hold, from the widest: any
#: stationary random set, any Boolean model, Boolean models of convex grains, of
#: isotropic convex grains
HYPOTHESES = ("stationary", "boolean", "convex", "isotropic")
#: What a check rejects when it fails, by its class
VERDICTS = {
    "stationary": "not a stationary random set",
    "boolean": "not a Boolean model",
    "convex": "not a Boolean model of convex grains",
    "isotropic": "not a Boolean model of isotropic convex grains",
}


@dataclass
class Check:
    """A check of :func:`boolean_checks`: its ``name``, the equation of Jeulin (2021) it
    tests (``reference``), the class of models (``hypothesis``, one of
    :data:`HYPOTHESES`) within which it must hold, and its ``relation`` (``">= 0"``: an
    inequality at every point; ``"= 0"``: an equality). At its worst point (``where``, among
    ``points``): the ``value`` of the statistic (in the units of the check), its standard
    ``error`` (block jackknife), the ``allowance`` of the lattice, and the ``margin`` by
    which the property holds, in standard errors (``(value + allowance) / error`` for an
    inequality, ``(allowance - |value|) / error`` for an equality). The check fails when the
    margin is below ``-tolerance``; ``passed`` is None when the image gives too few points
    to check."""

    name: str
    reference: str
    hypothesis: str
    relation: str
    value: float
    error: float
    allowance: float
    margin: float
    tolerance: float
    passed: bool | None
    where: str = ""
    points: int = 0

    def as_dict(self) -> dict:
        return {"name": self.name, "reference": self.reference, "hypothesis": self.hypothesis,
                "relation": self.relation, "value": self.value, "error": self.error,
                "allowance": self.allowance, "margin": self.margin,
                "tolerance": self.tolerance, "passed": self.passed, "where": self.where,
                "points": self.points}  # fmt: skip


@dataclass
class BooleanChecks:
    """The checks of the Boolean hypothesis on a phase of an image (see the module): the
    list of :class:`Check`, the fraction ``p`` of the phase, the share of Boolean images
    that a check rejects by noise at most (``false_alarm``, None when a fixed tolerance was
    given), the number of ``blocks`` of the jackknife, and the parameters of the Boolean
    model of isotropic convex grains that the capacities give (``parameters``: ``θ``,
    ``θ S̄`` and ``θ M̄`` in space, ``θ`` and ``θ L̄`` in the plane, with their errors,
    ``-log q``, and the Euler densities measured and predicted by Miles' formulas)."""

    checks: list[Check]
    volume_fraction: float
    planar: bool
    false_alarm: float | None
    blocks: int
    parameters: dict = field(default_factory=dict)

    @property
    def failed(self) -> list[Check]:
        """The checks that fail."""
        return [c for c in self.checks if c.passed is False]

    @property
    def rejected(self) -> bool:
        """Whether a check fails: the image is not a Boolean model of isotropic convex
        grains (:attr:`verdict` says which wider class it is not either)."""
        return bool(self.failed)

    @property
    def verdict(self) -> str:
        """The widest class of models that a failed check rejects, or ``"not rejected"``."""
        for hypothesis in HYPOTHESES:
            if any(c.hypothesis == hypothesis for c in self.failed):
                return VERDICTS[hypothesis]
        return "not rejected"

    def check(self, name: str) -> Check:
        """The check of that name."""
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)

    def table(self) -> str:
        """The checks as a plain text table."""
        lines = [f"{'check':44s} {'holds for':10s} {'value':>10s} {'error':>9s} "
                 f"{'margin':>7s} {'tol.':>5s}  verdict"]  # fmt: skip
        for c in self.checks:
            verdict = {None: "-", True: "pass", False: "FAIL"}[c.passed]
            lines.append(f"{c.name:44s} {c.hypothesis:10s} {c.value:10.3g} {c.error:9.2g} "
                         f"{c.margin:7.2f} {c.tolerance:5.2f}  {verdict}")  # fmt: skip
        lines.append(f"verdict: {self.verdict}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {"volume_fraction": self.volume_fraction, "planar": self.planar,
                "false_alarm": self.false_alarm,
                "blocks": self.blocks, "verdict": self.verdict, "rejected": self.rejected,
                "parameters": self.parameters,
                "checks": [c.as_dict() for c in self.checks]}  # fmt: skip


# ----------------------------------------------------------------------------------
# Estimates of Q on the blocks of the image


def _shift(x: np.ndarray, offset, periodic: bool) -> np.ndarray:
    """``y[i] = x[i + offset]``; outside the box ``False`` unless periodic."""
    offset = [int(o) for o in offset]
    if periodic:
        return np.roll(x, [-o for o in offset], axis=(0, 1, 2))
    out = np.zeros_like(x)
    src, dst = [], []
    for o, n in zip(offset, x.shape, strict=True):
        if abs(o) >= n:
            return out
        src.append(slice(o, n) if o >= 0 else slice(0, n + o))
        dst.append(slice(0, n - o) if o >= 0 else slice(-o, n))
    out[tuple(dst)] = x[tuple(src)]
    return out


class _Blocks:
    """The anchors of the probes split into blocks along the axes; the estimate of a
    probability over all of them and over all but one block in turn."""

    def __init__(self, shape, counts, periodic: bool):
        self.shape = tuple(int(n) for n in shape)
        self.periodic = bool(periodic)
        self.edges = [np.linspace(0, n, int(b) + 1).round().astype(int)
                      for n, b in zip(self.shape, counts, strict=True)]  # fmt: skip
        self.m = int(np.prod([len(e) - 1 for e in self.edges]))

    def _sums(self, field: np.ndarray) -> np.ndarray:
        s = field
        for axis in range(3):
            s = np.add.reduceat(s, self.edges[axis][:-1], axis=axis, dtype=np.int64)
        return s.ravel().astype(float)

    def _counts(self, lo, hi) -> np.ndarray:
        """The anchors in ``[lo, hi)`` along each axis, by block."""
        per_axis = [np.clip(np.minimum(e[1:], b) - np.maximum(e[:-1], a), 0, None)
                    for e, a, b in zip(self.edges, lo, hi, strict=True)]  # fmt: skip
        return np.einsum("i,j,k->ijk", *per_axis).ravel().astype(float)

    def probability(self, field: np.ndarray, offsets) -> np.ndarray:
        """``[P, P_{-1}, ..., P_{-m}]``: the mean of ``field`` (an indicator at the anchors
        of a probe of points at ``offsets`` from its anchor) over the anchors whose probe
        lies in the box (all of them when periodic), and over them without each block."""
        if self.periodic:
            lo, hi = (0, 0, 0), self.shape
        else:
            offsets = np.asarray(offsets, dtype=int).reshape(-1, 3)
            lo = np.maximum(0, -offsets.min(axis=0))
            hi = np.asarray(self.shape) - np.maximum(0, offsets.max(axis=0))
            if np.any(hi <= lo):
                return np.full(self.m + 1, np.nan)
            mask = np.zeros(self.shape, dtype=bool)
            mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
            field = field & mask
        sums, counts = self._sums(field), self._counts(lo, hi)
        total, n = sums.sum(), counts.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.concatenate([[total / n], (total - sums) / (n - counts)])
        return out


def _jackknife(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The estimate (the first row) and the standard error of the block jackknife (the
    other rows: the estimates without each block)."""
    values = np.asarray(values, dtype=float)
    loo = values[1:]
    m = len(loo)
    error = np.sqrt((m - 1) / m * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
    return values[0], error


def _lstsq(design: np.ndarray, y: np.ndarray, error: np.ndarray) -> np.ndarray:
    """The coefficients (one row per replicate) of the least squares of ``y`` (replicates x
    points) on the columns of ``design``, each point weighted by its precision."""
    w = 1.0 / np.maximum(error, 1e-9 * (np.abs(y[0]).max() + 1e-300))
    a = design * w[:, None]
    coef, *_ = np.linalg.lstsq(a, (y * w[None, :]).T, rcond=None)
    return coef.T


# ----------------------------------------------------------------------------------
# The convex sets of the lattice and their Minkowski functionals


def _ball_offsets(radius: float, spacing, axes) -> np.ndarray:
    """The offsets (k x 3 integers) of the voxels of the digital ball: their centres within
    ``radius`` of the anchor, in the plane of the axes."""
    reach = [int(np.floor(radius / spacing[a] + 1e-9)) if a in axes else 0 for a in range(3)]
    grid = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij"),
                    axis=-1).reshape(-1, 3)  # fmt: skip
    return grid[np.linalg.norm(grid * spacing, axis=1) <= radius * (1.0 + 1e-12)]


def _flat_functionals(points: np.ndarray, planar: bool) -> tuple[float, ...]:
    """The functionals of points that span less than the space: a segment (``L = 2 l``; in
    space ``M = π l``) or, in space, a flat polygon (``S = 2 A``, ``M = π L / 2``)."""
    centred = points - points.mean(axis=0)
    _, sv, vt = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.sum(sv > 1e-9 * max(sv.max(), 1e-300)))
    if rank == 0:
        return (0.0, 0.0) if planar else (0.0, 0.0, 0.0)
    if rank == 1:
        t = centred @ vt[0]
        length = float(t.max() - t.min())
        return (length / math.pi, 0.0) if planar else (length / 4.0, 0.0, 0.0)
    flat = ConvexHull(centred @ vt[:2].T)  # a polygon in space
    return (math.pi * flat.area / 2.0 / (4.0 * math.pi), 2.0 * flat.volume / (4.0 * math.pi), 0.0)


def _hull_functionals(points: np.ndarray, planar: bool) -> tuple[float, ...]:
    """The Minkowski functionals of the convex hull of points: ``(L / 2π, A)`` in the plane
    (perimeter, area), ``(M / 4π, S / 4π, V)`` in space (integral of mean curvature: the
    edges times half their exterior angles; surface; volume)."""
    pts = points[:, :2] if planar else points
    try:
        hull = ConvexHull(pts)
    except (QhullError, ValueError):  # fewer points than the space, or flat
        return _flat_functionals(pts, planar)
    if planar:
        return (hull.area / (2.0 * math.pi), hull.volume)
    normals = hull.equations[:, :3]
    faces: dict[tuple[int, int], list[int]] = {}
    for f, simplex in enumerate(hull.simplices):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            faces.setdefault(tuple(sorted((int(simplex[a]), int(simplex[b])))), []).append(f)
    mean_curvature = 0.0
    for (i, j), fs in faces.items():
        if len(fs) == 2:
            cos = float(np.clip(normals[fs[0]] @ normals[fs[1]], -1.0, 1.0))
            mean_curvature += np.linalg.norm(pts[i] - pts[j]) * math.acos(cos) / 2.0
    return (mean_curvature / (4.0 * math.pi), hull.area / (4.0 * math.pi), hull.volume)


def _box_functionals(sides, planar: bool) -> tuple[float, ...]:
    """The Minkowski functionals of a rectangle or a box of these sides (as above)."""
    if planar:
        a, b = sides[0], sides[1]
        return (2.0 * (a + b) / (2.0 * math.pi), a * b)
    a, b, c = sides
    return ((a + b + c) / 4.0, 2.0 * (a * b + b * c + c * a) / (4.0 * math.pi), a * b * c)


# ----------------------------------------------------------------------------------
# The checks


def _inequality(name, reference, hypothesis, values, errors, allowances, wheres, tolerance):
    """The check that every value be at least ``-allowance``, within the tolerance (a
    function of the number of points and of the sides)."""
    values, errors = np.asarray(values, float), np.asarray(errors, float)
    allowances = np.broadcast_to(np.asarray(allowances, float), values.shape)
    ok = np.isfinite(values) & np.isfinite(errors)
    if not ok.any():
        return _skipped(name, reference, hypothesis, ">= 0", "too few points")
    z = tolerance(int(ok.sum()), False)
    margins = np.where(ok, (values + allowances) / np.maximum(errors, 1e-12), np.inf)
    k = int(np.argmin(margins))
    return Check(name, reference, hypothesis, ">= 0", float(values[k]), float(errors[k]),
                 float(allowances[k]), float(margins[k]), float(z), bool(margins[k] >= -z),
                 wheres[k], int(ok.sum()))  # fmt: skip


def _equality(name, reference, hypothesis, values, errors, allowances, wheres, tolerance):
    """The check that every value be 0 within its allowance and the tolerance."""
    values, errors = np.asarray(values, float), np.asarray(errors, float)
    allowances = np.broadcast_to(np.asarray(allowances, float), values.shape)
    ok = np.isfinite(values) & np.isfinite(errors)
    if not ok.any():
        return _skipped(name, reference, hypothesis, "= 0", "too few points")
    z = tolerance(int(ok.sum()), True)
    margins = np.where(ok, (allowances - np.abs(values)) / np.maximum(errors, 1e-12), np.inf)
    k = int(np.argmin(margins))
    return Check(name, reference, hypothesis, "= 0", float(values[k]), float(errors[k]),
                 float(allowances[k]), float(margins[k]), float(z), bool(margins[k] >= -z),
                 wheres[k], int(ok.sum()))  # fmt: skip


def _skipped(name, reference, hypothesis, relation, why) -> Check:
    return Check(name, reference, hypothesis, relation, math.nan, math.nan, math.nan,
                 math.nan, math.nan, None, why)  # fmt: skip


def _second_differences(f: np.ndarray, step: int) -> tuple[np.ndarray, list[int]]:
    """``f(l) - 2 f(l + k) + f(l + 2k)`` (replicates x points) at ``l = 0, k, 2k, ...``."""
    n = f.shape[1]
    starts = list(range(0, n - 2 * step, step))
    if not starts:
        return np.zeros((f.shape[0], 0)), []
    s = np.asarray(starts)
    return f[:, s] - 2.0 * f[:, s + step] + f[:, s + 2 * step], starts


def _unit(a: int) -> np.ndarray:
    e = np.zeros(3, dtype=int)
    e[a] = 1
    return e


def _distances(comp: np.ndarray, spacing, periodic: bool, planar: bool, reach: float):
    """The distance from each voxel to the phase (0 in the phase), across the faces of a
    periodic image (a section in its plane)."""
    if planar:
        plane = comp[:, :, 0]
        if periodic:
            pad = int(np.ceil(reach / spacing[:2].min())) + 1
            big = np.pad(plane, pad, mode="wrap")
            d = ndimage.distance_transform_edt(big, sampling=spacing[:2])[pad:-pad, pad:-pad]
        else:
            d = ndimage.distance_transform_edt(plane, sampling=spacing[:2])
        return d[:, :, None]
    if periodic:
        pad = int(np.ceil(reach / spacing.min())) + 1
        big = np.pad(comp, pad, mode="wrap")
        return ndimage.distance_transform_edt(big, sampling=spacing)[pad:-pad, pad:-pad,
                                                                      pad:-pad]  # fmt: skip
    return ndimage.distance_transform_edt(comp, sampling=spacing)


def _lattice_radii(reach: float, spacing, axes, count: int = 24) -> np.ndarray:
    """Some ``count`` distances of the lattice up to ``reach`` (the radii at which a digital
    ball gains voxels), the six smallest all kept."""
    radii = np.unique(np.linalg.norm(_ball_offsets(reach, spacing, axes) * spacing, axis=1))
    radii = radii[radii > 0.0]
    if len(radii) <= count:
        return radii
    rest = np.unique(np.rint(np.linspace(6, len(radii) - 1, count - 6)).astype(int))
    return np.unique(np.concatenate([radii[:6], radii[rest]]))


def _ball_functionals(radius: float, spacing, axes, planar: bool) -> tuple[float, ...]:
    """The Minkowski functionals of the convex hull of the digital ball (from its outer
    voxels)."""
    offsets = _ball_offsets(radius, spacing, axes)
    points = offsets * spacing
    norms = np.linalg.norm(points, axis=1)
    outer = points[norms >= radius - 2.0 * float(np.max(spacing[list(axes)]))]
    return _hull_functionals(outer if len(outer) > (3 if planar else 4) else points, planar)


def _euler_field(mask: np.ndarray, axes, periodic: bool) -> np.ndarray:
    """The terms of the Euler characteristic of the complex of the voxels of the phase in
    the space of ``axes`` (vertices - edges + squares - cubes, as
    :func:`~morphogen.analysis.morphology.euler_characteristic` and
    :func:`~morphogen.morphology.identification.euler_density_2d`), each anchored at its
    first voxel: their sum over the image is its Euler characteristic (that of the sections
    normal to the third axis, summed, for two axes)."""
    total = mask.astype(np.int64)
    for a in axes:
        total -= mask & _shift(mask, _unit(a), periodic)
    for a, b in [(a, b) for a in axes for b in axes if a < b]:
        pair = mask & _shift(mask, _unit(a), periodic)
        total += pair & _shift(pair, _unit(b), periodic)
    if len(axes) == 3:
        cube = mask & _shift(mask, _unit(0), periodic)
        cube = cube & _shift(cube, _unit(1), periodic)
        cube = cube & _shift(cube, _unit(2), periodic)
        total -= cube
    return total


def _density(grid: _Blocks, field: np.ndarray, measure: float) -> np.ndarray:
    """The replicates of the sum of a field per unit ``measure`` of a voxel."""
    sums = grid._sums(field)
    n = grid._counts((0, 0, 0), grid.shape)
    whole = sums.sum() / (n.sum() * measure)
    return np.concatenate([[whole], (sums.sum() - sums) / ((n.sum() - n) * measure)])


def boolean_checks(image, phase: int = 1, *, false_alarm: float = 1e-3,
                   z: float | None = None, rtol: float = 0.05, euler_rtol: float = 0.25,
                   blocks: int | None = None, floor: float = 0.05,
                   max_size: float | None = None) -> BooleanChecks:  # fmt: skip
    """The checks of the hypothesis that ``phase`` of an image of phases (a volume, or a
    section one voxel thick along z) is a Boolean model (see the module), on its
    capacities: segments along its axes, digital balls (discs) and cubes (squares) of the
    sizes where ``Q(K) / q`` stays above ``floor`` (and within ``max_size``, by default a
    third of the box for segments and a quarter for balls and cubes), pairs of points along
    the axes and triplets in their planes, out to twice the range of the correlations
    (within half a block of the jackknife).

    The errors are those of the block jackknife, ``blocks`` blocks along each axis (4 in a
    section and 3 in a volume by default). The tolerance of a check of ``n`` points is the
    quantile of Student's law of ``m - 1`` degrees of freedom (``m`` the blocks) that its
    worst point exceeds by noise alone with the probability ``false_alarm / n`` (one-sided
    for an inequality, two-sided for an equality; Bonferroni's bound): a Boolean image
    fails each check by noise at most that often (3.7 errors for one point of a volume,
    5.1 for its 75 triplets, at the default 10⁻³). ``z``: a fixed tolerance instead.
    ``rtol``: the allowance of the checks on digital balls and cubes, a share of the scale of
    each; ``euler_rtol``: that of the Euler densities, a share of ``q θ``. A periodic image
    is probed on its torus, another by minus sampling (the probes inside the box)."""
    if not isinstance(image, VoxelImage):
        arr = np.asarray(image)
        image = VoxelImage(arr if arr.ndim == 3 else arr[:, :, None])
    mask = indicator(image, phase)
    p = float(mask.mean())
    if not 0.0 < p < 1.0:
        raise ValueError("boolean_checks: the phase must fill part of the image, not all")
    comp = ~mask
    spacing = np.asarray(image.spacing, dtype=float)
    periodic = bool(image.periodic)
    planar = mask.shape[2] == 1
    axes = (0, 1) if planar else (0, 1, 2)
    dim = len(axes)
    if blocks is None:
        blocks = 4 if planar else 3
    if int(blocks) < 2:
        raise ValueError("blocks: at least 2 along each axis")
    grid = _Blocks(mask.shape, [int(blocks) if a in axes else 1 for a in range(3)], periodic)

    def tolerance(points: int, two_sided: bool) -> float:
        if z is not None:
            return float(z)
        share = float(false_alarm) / max(points, 1) / (2.0 if two_sided else 1.0)
        return float(scipy.stats.t.isf(share, grid.m - 1))

    def on(window, *fields) -> list[np.ndarray]:
        """The replicates of the probabilities of the fields, all on the anchors whose
        configuration of points ``window`` (offsets) lies in the box."""
        return [grid.probability(f, window) for f in fields]

    origin = np.zeros((1, 3), dtype=int)
    q = grid.probability(comp, origin)
    extent = min(mask.shape[a] * spacing[a] for a in axes)

    def limit(share):
        return share * extent if max_size is None else min(share * extent, float(max_size))

    names = "xyz"
    solids = ("discs", "squares") if planar else ("balls", "cubes")

    # ---- the families of convex sets, each on the anchors of its largest member
    def segment_family(a, count=None):
        """Q of segments of 1, 2, ... points along the axis ``a``: until ``Q / q`` falls
        below ``floor`` (count None, each on its own anchors), or ``count`` of them on the
        anchors of the longest."""
        e = _unit(a)
        stop = int(limit(1.0 / 3.0) / spacing[a]) + 1 if count is None else count
        window = None if count is None else np.vstack([origin, (count - 1) * e])
        run = comp.copy()
        values = [q if window is None else grid.probability(comp, window)]
        for n in range(2, stop + 1):
            run &= _shift(comp, (n - 1) * e, periodic)
            v = grid.probability(run, np.vstack([origin, (n - 1) * e]) if window is None
                                 else window)  # fmt: skip
            if count is None and (not np.isfinite(v[0]) or v[0] < floor * q[0]):
                break
            values.append(v)
        return np.column_stack(values)

    dist = _distances(comp, spacing, periodic, planar, limit(0.25))

    def ball_family(dist, radii=None):
        out, kept = [], []
        largest = None if radii is None else _ball_offsets(radii[-1], spacing, axes)
        out.append(q if largest is None else grid.probability(comp, largest))
        for r in _lattice_radii(limit(0.25), spacing, axes) if radii is None else radii:
            window = _ball_offsets(r, spacing, axes) if largest is None else largest
            v = grid.probability(comp & (dist > r * (1.0 + 1e-12)), window)
            if radii is None and (not np.isfinite(v[0]) or v[0] < floor * q[0]):
                break
            out.append(v)
            kept.append(float(r))
        return np.column_stack(out), kept

    def cube_family(count=None):
        out = []
        stop = int(limit(0.25) / spacing[list(axes)].max()) + 1 if count is None else count
        far = np.asarray([stop - 1 if a in axes else 0 for a in range(3)])
        largest = None if count is None else np.vstack([origin, far])
        out.append(q if largest is None else grid.probability(comp, largest))
        for n in range(2, stop + 1):
            block = comp
            for a in axes:
                run = block.copy()
                for k in range(1, n):
                    run &= _shift(block, k * _unit(a), periodic)
                block = run
            corner = np.asarray([n - 1 if a in axes else 0 for a in range(3)])
            v = grid.probability(block, np.vstack([origin, corner]) if largest is None
                                 else largest)  # fmt: skip
            if count is None and (not np.isfinite(v[0]) or v[0] < floor * q[0]):
                break
            out.append(v)
        return np.column_stack(out)

    segments = {a: segment_family(a) for a in axes}
    balls, radii = ball_family(dist)
    cubes = cube_family()
    if not periodic:  # again, every size on the anchors of the largest
        segments = {a: segment_family(a, segments[a].shape[1]) for a in axes}
        if radii:
            balls, _ = ball_family(dist, radii)
        if cubes.shape[1] > 1:
            cubes = cube_family(cubes.shape[1])
    del dist

    families = {}
    for a in axes:
        sizes = np.arange(segments[a].shape[1]) * spacing[a]
        w = np.zeros((len(sizes), dim))
        w[:, 0] = sizes / math.pi if planar else sizes / 4.0  # L / 2π = l / π, M / 4π = l / 4
        families[f"segments along {names[a]}"] = (segments[a], w, sizes, True)
    ball_w = [(0.0,) * dim, *(_ball_functionals(r, spacing, axes, planar) for r in radii)]
    families[solids[0]] = (balls, np.asarray(ball_w), np.asarray([0.0, *radii]), False)
    cube_n = np.arange(cubes.shape[1])
    cube_w = [_box_functionals(np.asarray([n if a in axes else 0 for a in range(3)]) * spacing,
                               planar) for n in cube_n]  # fmt: skip
    families[solids[1]] = (cubes, np.asarray(cube_w),
                           cube_n * float(spacing[list(axes)].mean()), False)  # fmt: skip

    # ---- the Steiner fits: -log Q + log q against the functionals of K
    fits, results = {}, {}
    for name, (fq, fw, sizes, exact) in families.items():
        cols = np.nonzero(np.any(fw[1:] != 0.0, axis=0))[0] if len(fw) > 1 else []
        if len(cols) == 0 or fq.shape[1] < len(cols) + 3:
            continue
        log_qf = np.log(fq[:, 0])
        y = -np.log(fq[:, 1:]) + log_qf[:, None]  # the sizes above 0
        _, err = _jackknife(y)
        ww = fw[1:][:, cols]
        coef = np.zeros((len(q), dim))
        coef[:, cols] = _lstsq(ww, y, err)
        fits[name] = coef
        s = sizes[1:] / sizes[1:].max()
        power = 2 if name.startswith("segments") else dim + 1
        more = _lstsq(np.column_stack([ww, s**power]), y, err)
        free = _lstsq(np.column_stack([np.ones(len(ww)), ww]), y - log_qf[:, None], err)
        results[name] = {
            "degree": _jackknife(more[:, -1]),  # the next degree, at the largest size
            "zero": _jackknife(free[:, 0] + log_qf),  # θ V̄ - (-log q)
            "terms": _jackknife(coef[:, cols] * ww[-1][None, :]),
            "allowance": 0.0 if exact else rtol * float(y[0].max()),
            "largest": float(sizes.max()),
        }  # fmt: skip

    checks: list[Check] = []
    # convex grains: the degree of the Steiner polynomials, their signs, their value at 0
    seg = [n for n in results if n.startswith("segments")]
    label = "segments: -log Q(l) linear"
    checks.append(
        _equality(
            label,
            "6.13, §6.8.1",
            "convex",
            [results[n]["degree"][0] for n in seg],
            [results[n]["degree"][1] for n in seg],
            0.0,
            [f"{n}: the term in l² at l = {results[n]['largest']:.3g}" for n in seg],
            tolerance,
        )
        if seg
        else _skipped(label, "6.13, §6.8.1", "convex", "= 0", "too few lengths")
    )
    for name in solids:
        label = f"{name}: -log Q of degree {dim}"
        if name not in results:
            checks.append(_skipped(label, "§6.8.1, 11.152", "convex", "= 0", "too few sizes"))
            continue
        r = results[name]
        checks.append(_equality(label, "§6.8.1, 11.152", "convex", [r["degree"][0]],
                                [r["degree"][1]], r["allowance"],
                                [f"the term of degree {dim + 1} at {r['largest']:.3g}"],
                                tolerance))  # fmt: skip
    values, errors, allows, wheres = [], [], [], []
    for name in solids:
        if name in results:
            t_val, t_err = (np.atleast_1d(x) for x in results[name]["terms"])
            values += list(t_val)
            errors += list(t_err)
            allows += [results[name]["allowance"]] * len(t_val)
            wheres += [f"{name}, the term {j + 1} at the largest size" for j in range(len(t_val))]
    label = "Steiner coefficients >= 0"
    checks.append(_inequality(label, "§6.8.1 (mixed volumes)", "convex", values, errors,
                              allows, wheres, tolerance) if values else
                  _skipped(label, "§6.8.1", "convex", ">= 0", "too few sizes"))  # fmt: skip
    fitted = list(results)
    label = "-log Q at size 0 = -log q"
    checks.append(_equality(label, "6.3 (θ V̄ = -log q)", "convex",
                            [results[n]["zero"][0] for n in fitted],
                            [results[n]["zero"][1] for n in fitted],
                            [results[n]["allowance"] for n in fitted], fitted, tolerance)
                  if fitted else _skipped(label, "6.3", "convex", "= 0",
                                          "too few sizes"))  # fmt: skip

    # isotropic convex grains: the same coefficients for every K, and Miles' formulas
    first = "θ L̄" if planar else "θ S̄"
    coefficient_names = ["θ L̄", "θ"] if planar else ["θ S̄", "θ M̄", "θ"]
    label = f"{first} of segments = of {solids[0]}"
    if seg and solids[0] in fits:
        seg_coef = np.mean([fits[n][:, 0] for n in seg], axis=0)
        diff, err = _jackknife(seg_coef - fits[solids[0]][:, 0])
        ref = float(fits[solids[0]][0, 0])
        checks.append(
            _equality(
                label,
                "11.152, 6.13",
                "isotropic",
                [diff],
                [err],
                rtol * abs(ref),
                [f"{first} = {ref:.4g}"],
                tolerance,
            )
        )
    else:
        checks.append(_skipped(label, "11.152, 6.13", "isotropic", "= 0", "too few sizes"))
    label = f"{solids[0]} and {solids[1]}: one set of coefficients"
    if solids[0] in fits and solids[1] in fits:
        d_val, d_err = _jackknife(fits[solids[0]] - fits[solids[1]])
        b_val, c_val = fits[solids[0]][0], fits[solids[1]][0]
        allows = rtol * np.maximum(np.abs(b_val), np.abs(c_val))
        checks.append(_equality(label, "11.152, 6.22", "isotropic", d_val, d_err, allows,
                                [f"{k}: {b:.4g} and {c:.4g}" for k, b, c in
                                 zip(coefficient_names, b_val, c_val, strict=True)],
                                tolerance))  # fmt: skip
    else:
        checks.append(_skipped(label, "11.152, 6.22", "isotropic", "= 0", "too few sizes"))

    # the coefficients of all the families together (isotropic grains), and Miles
    parameters: dict = {"-log q": float(-np.log(q[0]))}
    rows_y, rows_w, rows_e = [], [], []
    for fq, fw, _sizes, _exact in families.values():
        if fq.shape[1] >= 2:
            y = -np.log(fq[:, 1:]) + np.log(fq[:, :1])
            rows_y.append(y)
            rows_w.append(fw[1:])
            rows_e.append(_jackknife(y)[1])
    euler_volume = _density(grid, _euler_field(mask, axes, periodic),
                            float(np.prod(spacing[list(axes)])))  # fmt: skip
    parameters["euler density"] = float(euler_volume[0])
    joint = None
    if rows_y:
        w = np.concatenate(rows_w, axis=0)
        if np.linalg.matrix_rank(w) == dim:
            joint = _lstsq(w, np.concatenate(rows_y, axis=1), np.concatenate(rows_e))
    if joint is not None:
        val, err = _jackknife(joint)
        for k, name in enumerate(coefficient_names):
            parameters[name] = float(val[k])
            parameters[f"{name} error"] = float(err[k])
        if planar:
            theta_l, theta = joint[:, 0], joint[:, 1]
            per = [("Euler density = Miles' formula", "6.16", euler_volume,
                    q * (theta - theta_l**2 / (4.0 * math.pi)), q * theta)]  # fmt: skip
        else:
            theta_s, theta_m, theta = joint[:, 0], joint[:, 1], joint[:, 2]
            in_volume = q * (
                theta - theta_m * theta_s / (4.0 * math.pi) + math.pi / 6.0 * (theta_s / 4.0) ** 3
            )  # Eq. 6.18
            sections = np.mean([_density(grid, _euler_field(mask, (a, b), periodic),
                                         float(spacing[a] * spacing[b]))
                                for a, b in ((0, 1), (0, 2), (1, 2))], axis=0)  # fmt: skip
            theta_2 = theta_m / (2.0 * math.pi)  # the intensity of the sections (§6.4)
            in_sections = q * (theta_2 - math.pi / 4.0 * (theta_s / 4.0) ** 2)  # Eq. 6.17
            parameters["euler density of sections"] = float(sections[0])
            per = [("Euler density = Miles' formula", "6.18", euler_volume, in_volume,
                    q * theta),
                   ("Euler density of sections = Miles' formula", "6.17", sections,
                    in_sections, q * theta_2)]  # fmt: skip
        for label, ref, measured, model, unit in per:
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = (measured - model) / np.abs(unit)
            r_val, r_err = _jackknife(rel)
            parameters[label.split(" =")[0].lower() + " (Miles)"] = float(model[0])
            checks.append(_equality(label, ref, "isotropic", [r_val], [r_err], euler_rtol,
                                    [f"{measured[0]:.4g} measured, {model[0]:.4g} predicted, "
                                     f"their difference in units of {float(unit[0]):.4g}"],
                                    tolerance))  # fmt: skip
    else:
        checks.append(_skipped("Euler density = Miles' formula", "6.16" if planar else "6.18",
                               "isotropic", "= 0", "too few sizes"))  # fmt: skip

    # ---- infinite divisibility and no negative correlation, each statistic on the anchors
    # of its whole configuration of points
    conv, logc = ([], [], []), ([], [], [])
    for a in axes:
        count = segments[a].shape[1]
        if count < 5:
            continue
        e = _unit(a)
        step = max(1, (count - 1) // 6)
        starts = list(range(0, count - 2 * step, step))
        needed: dict[int, list] = {}  # steps of a segment -> (its triple, its place)
        for t, start in enumerate(starts):
            for place, steps in enumerate((start, start + step, start + 2 * step)):
                needed.setdefault(steps, []).append((t, place))
        found = np.zeros((len(starts), 3, grid.m + 1))
        run = comp.copy()
        for steps in range(max(needed) + 1):  # one pass: the segments grow a step at a time
            if steps:
                run &= _shift(comp, steps * e, periodic)
            for t, place in needed.get(steps, []):
                window = np.vstack([origin, (starts[t] + 2 * step) * e])
                found[t, place] = grid.probability(run, window)
        for t, start in enumerate(starts):
            f0, f1, f2 = found[t]
            where = (f"along {names[a]}, l = {start * spacing[a]:.3g}, "
                     f"step {step * spacing[a]:.3g}")  # fmt: skip
            for out, stat in (
                (conv, f0 - 2.0 * f1 + f2),
                (logc, np.log(f0) - 2.0 * np.log(f1) + np.log(f2)),
            ):
                v, er = _jackknife(stat)
                out[0].append(v)
                out[1].append(er)
                out[2].append(where)
    for label, ref, hyp, (v, er, where) in (
        ("Q(l) convex", "6.25", "stationary", conv),
        ("log Q(l) convex", "6.25 (IDRACS)", "boolean", logc),
    ):
        checks.append(_inequality(label, ref, hyp, v, er, 0.0, where, tolerance) if v else
                      _skipped(label, ref, hyp, ">= 0", "too few lengths"))  # fmt: skip

    # pairs along the axes, out to twice the range of the correlations (half a block)
    shifted = {}

    def shift(offset):
        key = tuple(int(o) for o in offset)
        if key not in shifted:
            shifted[key] = _shift(comp, key, periodic)
        return shifted[key]

    max_pair = {a: max(2, mask.shape[a] // 4) for a in axes}
    values, errors, wheres, rho = [], [], [], []
    for a in axes:
        e = _unit(a)
        r_a = []
        for s in range(1, max_pair[a] + 1):
            window = np.vstack([origin, s * e])
            qa, qh = on(window, comp, comp & shift(s * e))
            v, er = _jackknife(qh - qa**2)
            values.append(v)
            errors.append(er)
            wheres.append(f"along {names[a]}, h = {s * spacing[a]:.3g}")
            r_a.append(v / max(qa[0] * (1.0 - qa[0]), 1e-12))
        rho.append(r_a)
    checks.append(_inequality("Q(h) >= q²", "p. 169, 6.26", "boolean", values, errors, 0.0,
                              wheres, tolerance))  # fmt: skip
    shortest = min(len(r) for r in rho)
    rho = np.mean([r[:shortest] for r in rho], axis=0)
    below = np.nonzero(np.abs(rho) < 0.05)[0]
    reach = int(below[0]) + 1 if len(below) else shortest
    half_block = min(mask.shape[a] // (2 * int(blocks)) for a in axes)
    lag_max = int(max(2, min(2 * reach, half_block, shortest)))
    lags = np.unique(np.rint(np.linspace(1, lag_max, 5)).astype(int))
    shifted.clear()

    values, errors, wheres = [], [], []
    for a in axes:
        e = _unit(a)
        for i, h in enumerate(lags):
            for h2 in lags[i:]:
                if h + h2 > max_pair[a]:
                    continue
                window = np.vstack([origin, h * e, (h + h2) * e])
                s1, s2 = shift(h * e), shift((h + h2) * e)
                qa, q12, q1, q2 = on(window, comp, comp & s2, comp & s1, s1 & s2)
                v, er = _jackknife(qa * q12 - q1 * q2)
                values.append(v)
                errors.append(er)
                wheres.append(f"along {names[a]}, h = {h * spacing[a]:.3g}, "
                              f"h' = {h2 * spacing[a]:.3g}")  # fmt: skip
        shifted.clear()
    label = "q Q(h + h') >= Q(h) Q(h')"
    checks.append(
        _inequality(label, "6.26", "boolean", values, errors, 0.0, wheres, tolerance)
        if values
        else _skipped(label, "6.26", "boolean", ">= 0", "too few lags")
    )

    # triplets {0, h₁, h₂} in the planes of the axes
    third, upper, order3, wheres = ([], []), ([], []), ([], []), []
    for i, j in [(i, j) for i in axes for j in axes if i < j]:
        for s in lags:
            for t in lags:
                h1, h2 = s * _unit(i), t * _unit(j)
                window = np.vstack([origin, h1, h2])
                s1, s2 = shift(h1), shift(h2)
                qa, q1, q2, q3, qt = on(window, comp, comp & s1, comp & s2, s1 & s2,
                                        comp & s1 & s2)  # fmt: skip
                for out, stat in ((third, qa * qt - q1 * q2),
                                  (upper, q1 * q2 * q3 - qa**3 * qt),
                                  (order3, qt - qa**3)):  # fmt: skip
                    v, er = _jackknife(stat)
                    out[0].append(v)
                    out[1].append(er)
                wheres.append(f"h₁ = {s * spacing[i]:.3g} along {names[i]}, "
                              f"h₂ = {t * spacing[j]:.3g} along {names[j]}")  # fmt: skip
        shifted.clear()
    for label, ref, (v, er) in (("q Q(h₁, h₂) >= Q(h₁) Q(h₂)", "6.27", third),
                                ("q³ Q(h₁, h₂) <= Q(h₁) Q(h₂) Q(h₂ - h₁)", "6.28", upper),
                                ("Q(h₁, h₂) >= q³", "6.12, p. 169", order3)):  # fmt: skip
        checks.append(
            _inequality(label, ref, "boolean", v, er, 0.0, wheres, tolerance)
            if v
            else _skipped(label, ref, "boolean", ">= 0", "too few lags")
        )
    alarm = None if z is not None else float(false_alarm)
    return BooleanChecks(checks, p, planar, alarm, grid.m, parameters)
