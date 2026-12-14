"""Point processes of interacting points (Jeulin 2021, §5.7–5.8): Gibbs processes of pair
interaction (Strauss; the hard-core Gibbs process) by a birth–death Metropolis–Hastings
chain, determinantal processes of a Gaussian kernel by their spectral algorithm, Poisson
points of a varying intensity by thinning, and the estimator of the pair correlation
function in a periodic box.

* **Strauss** (Strauss 1975; Kelly & Ripley 1976): the density ``β^n γ^{s(x)}`` with
  respect to the Poisson process of unit intensity, ``s(x)`` the number of pairs closer than
  ``R``; ``0 <= γ <= 1`` (``γ = 1``: Poisson of intensity ``β``; ``γ = 0``: the hard-core
  Gibbs process, no pair closer than ``R``). The chain of Geyer & Møller (1994) proposes a
  birth (a uniform point) or a death (a point of the pattern) with probability 1/2, and
  accepts them with the ratios ``β |W| γ^{t(u, x)} / (n + 1)`` and ``n / (β |W| γ^{t(x_i,
  x \\ x_i)})``, ``t`` the neighbours within ``R``. Its intensity has no closed form; the
  Poisson–saddlepoint approximation of Baddeley & Nair (2012), ``λ = β e^{-λ G}``, ``G =
  (1 - γ) |B_R|``, solved by Lambert's W, is close at moderate densities
  (:func:`strauss_intensity`), and inverted for ``β`` (:func:`strauss_beta`).
* **Determinantal, Gaussian kernel** (Macchi 1975; Lavancier, Møller & Rubak 2015): the
  kernel ``C(h) = ρ exp(-|h|²/α²)``, its intensity ``ρ`` and pair correlation ``g(r) = 1 -
  exp(-2 r²/α²)``, exactly, for ``α <= 1 / (√π ρ^{1/d})``. On a periodic box of sides ``L``
  the kernel's eigenfunctions are the waves ``e^{2πi k·x/L}`` and its eigenvalues ``φ(k/L)``,
  ``φ(ω) = ρ (√π α)^d exp(-π² α² |ω|²)`` the Fourier transform of ``C``: each wave is kept with
  the probability of its eigenvalue, and the points are drawn one after the other from the
  projection kernel of the kept waves (Hough et al. 2006), by rejection.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.special import lambertw


def ball_volume(radius: float, dim: int = 3) -> float:
    """The volume of the ball of radius ``radius`` in dimension 2 or 3."""
    return math.pi * radius**2 if dim == 2 else 4.0 / 3.0 * math.pi * radius**3


def strauss_intensity(beta: float, gamma: float, radius: float, dim: int = 3) -> float:
    """The Poisson–saddlepoint approximation of the intensity of a Strauss process
    (Baddeley & Nair 2012): ``λ = W(β G) / G``, ``G = (1 - γ) |B_R|`` (``β`` at ``γ = 1``)."""
    g = (1.0 - gamma) * ball_volume(radius, dim)
    if g <= 0.0:
        return float(beta)
    return float(lambertw(beta * g).real / g)


def strauss_beta(intensity: float, gamma: float, radius: float, dim: int = 3) -> float:
    """The activity ``β`` whose Strauss process has the intensity ``intensity`` by the
    Poisson–saddlepoint approximation: ``β = λ e^{λ G}``."""
    return float(intensity * math.exp(intensity * (1.0 - gamma) * ball_volume(radius, dim)))


@njit(cache=True)
def _neighbours(points, n, x, radius2, lengths, periodic, skip):
    count = 0
    for i in range(n):
        if i == skip:
            continue
        d2 = 0.0
        for a in range(points.shape[1]):
            d = points[i, a] - x[a]
            if periodic:
                d -= lengths[a] * math.floor(d / lengths[a] + 0.5)
            d2 += d * d
        if d2 < radius2:
            count += 1
    return count


@njit(cache=True)
def _strauss_chain(points, n, lower, lengths, beta, gamma, radius, periodic, u):
    """``len(u)`` birth–death proposals, ``u`` their uniforms: the move, the place of a
    birth or the point that dies, the acceptance."""
    volume = 1.0
    for a in range(lengths.shape[0]):
        volume *= lengths[a]
    r2 = radius * radius
    dim = lengths.shape[0]
    x = np.empty(dim)
    for s in range(u.shape[0]):
        if u[s, 0] < 0.5:  # a birth
            for a in range(dim):
                x[a] = lower[a] + u[s, 1 + a] * lengths[a]
            t = _neighbours(points, n, x, r2, lengths, periodic, -1)
            if gamma == 0.0 and t > 0:
                continue
            if u[s, dim + 1] < beta * volume * gamma**t / (n + 1):
                if n == points.shape[0]:
                    grown = np.empty((2 * points.shape[0] + 16, dim))
                    grown[:n] = points[:n]
                    points = grown
                points[n] = x
                n += 1
        elif n > 0:  # a death
            i = min(int(u[s, 1] * n), n - 1)
            t = _neighbours(points, n, points[i], r2, lengths, periodic, i)
            if (gamma > 0.0 or t == 0) and u[s, dim + 1] * beta * volume * gamma**t < n:
                points[i] = points[n - 1]
                n -= 1
    return points, n


def strauss(rng: np.random.Generator, lower, upper, beta: float, gamma: float, radius: float,
            *, periodic: bool = True, sweeps: int = 60) -> np.ndarray:  # fmt: skip
    """A Strauss process (``γ = 0``: the hard-core Gibbs process) of activity ``beta`` in the
    box ``[lower, upper]`` (2 or 3 coordinates), periodic or not, by ``sweeps`` times the
    expected number of points of birth–death proposals from a Poisson pattern of intensity
    ``strauss_intensity`` (from an empty pattern for ``γ = 0``, with births only first)."""
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"interaction: in [0, 1], got {gamma}")
    if beta <= 0.0 or radius < 0.0:
        raise ValueError("strauss: a positive activity and a non-negative radius")
    dim = len(lengths)
    volume = float(np.prod(lengths))
    mean = strauss_intensity(beta, gamma, radius, dim) * volume
    if gamma == 0.0:
        start = np.empty((max(int(2 * mean) + 16, 16), dim))
        n0 = 0
    else:
        n0 = int(rng.poisson(mean))
        start = np.empty((max(2 * n0 + 16, 16), dim))
        start[:n0] = lower + rng.random((n0, dim)) * lengths
    steps = int(max(sweeps * max(mean, 10.0), 2000))
    points, n = start, n0
    for begin in range(0, steps, 200_000):
        u = rng.random((min(200_000, steps - begin), dim + 2))
        points, n = _strauss_chain(points, n, lower, lengths, float(beta), float(gamma),
                                   float(radius), bool(periodic), u)  # fmt: skip
    return np.array(points[:n])


def dpp_max_range(intensity: float, dim: int = 3) -> float:
    """The largest range ``α`` of a Gaussian determinantal process of intensity ``ρ``:
    ``1 / (√π ρ^{1/d})``, where its spectral density reaches 1."""
    return 1.0 / (math.sqrt(math.pi) * intensity ** (1.0 / dim))


def dpp_pair_correlation(r, alpha: float) -> np.ndarray:
    """The pair correlation of the Gaussian determinantal process, ``1 - exp(-2 r²/α²)``."""
    r = np.asarray(r, dtype=float)
    return 1.0 - np.exp(-2.0 * r * r / (alpha * alpha))


def determinantal_gaussian(rng: np.random.Generator, lower, upper, intensity: float,
                           alpha: float, *, max_points: int = 20000) -> np.ndarray:  # fmt: skip
    """The determinantal process of the Gaussian kernel ``ρ exp(-|h|²/α²)`` on the periodic
    box ``[lower, upper]`` (2 or 3 coordinates), by its spectral algorithm."""
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    dim = len(lengths)
    if not 0.0 < alpha <= dpp_max_range(intensity, dim) * (1.0 + 1e-12):
        raise ValueError(f"range: in (0, {dpp_max_range(intensity, dim):.6g}] for an "
                         f"intensity {intensity:g} (the largest range of the kernel)")  # fmt: skip
    peak = intensity * (math.sqrt(math.pi) * alpha) ** dim
    # the frequencies whose eigenvalue exceeds 1e-12 of the peak
    cut = math.sqrt(max(math.log(peak / 1e-12), 0.0)) / (math.pi * alpha)
    ranges = [np.arange(-math.ceil(cut * L), math.ceil(cut * L) + 1) for L in lengths]
    grids = np.meshgrid(*ranges, indexing="ij")
    k = np.stack([g.ravel() for g in grids], axis=1).astype(float)
    omega2 = np.sum((k / lengths) ** 2, axis=1)
    eig = np.minimum(peak * np.exp(-((math.pi * alpha) ** 2) * omega2), 1.0)
    kept = k[rng.random(len(eig)) < eig]
    n = len(kept)
    if n > max_points:
        raise ValueError(f"determinantal process of {n} points: more than {max_points}")
    if n == 0:
        return np.empty((0, dim))
    freq = 2.0 * math.pi * kept / lengths  # the waves exp(i freq . x)
    conj = np.zeros((n, n), dtype=complex)  # the conjugates of an orthonormal basis of the
    points = np.empty((n, dim))  # span of the waves at the points drawn
    for i in range(n):
        batch = min(4096, max(32, 4 * n // (n - i)))  # about 4 / the mean acceptance
        while True:
            x = rng.random((batch, dim)) * lengths
            v = np.exp(1j * (x @ freq.T)) / math.sqrt(n)  # |v| = 1 at every point
            c = v @ conj[:i].T if i else np.zeros((batch, 0), dtype=complex)
            left = 1.0 - np.sum(np.abs(c) ** 2, axis=1)  # what the drawn points leave of v
            hit = np.flatnonzero(rng.random(batch) < left)
            if hit.size:
                j = int(hit[0])
                break
        w = v[j] - (np.conj(np.conj(c[j]) @ conj[:i]) if i else 0.0)
        conj[i] = np.conj(w / np.linalg.norm(w))
        points[i] = lower + x[j]
    return points


def inhomogeneous_poisson(rng: np.random.Generator, lower, upper, intensity,
                          top: float) -> np.ndarray:  # fmt: skip
    """Poisson points of the intensity function ``intensity(points)`` (at most ``top``) in
    the box ``[lower, upper]``, by thinning Poisson points of intensity ``top``."""
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    n = int(rng.poisson(top * float(np.prod(lengths))))
    pts = lower + rng.random((n, len(lengths))) * lengths
    rate = np.asarray(intensity(pts), dtype=float)
    if np.any(rate > top * (1.0 + 1e-9)) or np.any(rate < 0.0):
        raise ValueError("the intensity must lie in [0, top]")
    return pts[rng.random(n) * top < rate]


def pair_correlation(points, lengths, edges) -> np.ndarray:
    """The pair correlation of points in a periodic box of sides ``lengths``, in the shells
    between ``edges``: the pairs counted over ``n (n - 1) / |W|`` times the volume of each
    shell (2 or 3 coordinates)."""
    pts = np.asarray(points, dtype=float)
    lengths = np.asarray(lengths, dtype=float)
    n, dim = pts.shape
    edges = np.asarray(edges, dtype=float)
    tree = cKDTree(np.mod(pts, lengths), boxsize=lengths)
    counts = np.array([tree.count_neighbors(tree, r) - n for r in edges], dtype=float)
    shells = np.diff(counts)
    volume = np.diff([ball_volume(r, dim) for r in edges])
    return shells / (n * (n - 1) / float(np.prod(lengths)) * volume)
