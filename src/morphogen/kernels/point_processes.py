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
* **Other pair potentials** (§5.7: ``φ_m = m Ψ_1 + Σ_{i>j} Ψ(x_i - x_j)``): the multiscale
  Strauss process, a pair potential constant by steps (``γ_k`` for the pairs at distances in
  ``[r_{k-1}, r_k)``; a hard core when ``γ_1 = 0``), and the soft core of Ogata & Tanemura
  (1984), ``Ψ(r) = (σ/r)^{2/κ}`` (``0 < κ < 2/d``), by the same chain; their intensity by the
  saddlepoint approximation ``λ = W(β G)/G``, ``G = ∫ (1 - e^{-Ψ(|h|)}) dh``: ``Σ_k (1 - γ_k)
  |shell_k|`` and ``σ^d |B_1| Γ(1 - κ d/2)``.
* **Saturation** (Geyer 1999): the density ``β^n Π_i γ^{min(s, t_i)}``, ``t_i`` the neighbours of
  ``x_i`` within ``R``: repulsive for ``γ < 1``, clustered for ``γ > 1`` (the saturation ``s``
  keeps it stable); when ``s`` exceeds every count, the Strauss process of interaction ``γ²``
  (each pair is counted from both of its points). At a high activity every point has ``s``
  neighbours and the process is Poisson of intensity ``β γ^s``: it clusters at low ones.
* **Other determinantal kernels** (Lavancier, Møller & Rubak 2015, Table 1): Whittle–Matérn,
  ``C(r) = ρ 2^{1-ν}/Γ(ν) (r/α)^ν K_ν(r/α)``, of spectral density ``ρ Γ(ν + d/2) (2√π α)^d /
  (Γ(ν) (1 + |2π α ω|²)^{ν + d/2})``, and Cauchy, ``C(r) = ρ (1 + (r/α)²)^{-ν - d/2}``, of
  spectral density ``ρ (√π α)^d 2^{1-ν} |2π α ω|^ν K_ν(|2π α ω|) / Γ(ν + d/2)``; their pair
  correlation ``1 - (C(r)/ρ)²`` exactly, for ``α`` at most where the spectral density reaches 1
  at 0.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import gamma as gamma_function
from scipy.special import kv, lambertw

from morphogen._jit import njit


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
    return _project(rng, lower, lengths, kept, max_points)


def _project(rng, lower, lengths, kept, max_points):
    """The points of the projection kernel of the waves ``kept`` (integer frequencies of the
    box), drawn one after the other by rejection (Hough et al. 2006)."""
    dim = len(lengths)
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


#: The pair potentials of :func:`gibbs`
POTENTIALS = ("steps", "soft_core")
#: The kernels of :func:`determinantal`
KERNELS = ("gaussian", "whittle_matern", "cauchy")


def unit_ball(dim: int) -> float:
    """The volume of the unit ball of dimension ``dim``."""
    return math.pi ** (dim / 2.0) / math.gamma(dim / 2.0 + 1.0)


def steps_integral(radii, gammas, dim: int = 3) -> float:
    """``G = ∫ (1 - e^{-Ψ}) dh`` of a pair potential constant by steps: ``Σ_k (1 - γ_k)
    (|B_{r_k}| - |B_{r_{k-1}}|)``."""
    out, inner = 0.0, 0.0
    for r, g in zip(radii, gammas, strict=True):
        out += (1.0 - g) * (ball_volume(r, dim) - inner)
        inner = ball_volume(r, dim)
    return out


def soft_core_integral(sigma: float, kappa: float, dim: int = 3) -> float:
    """``G`` of the soft core ``(σ/r)^{2/κ}``: ``σ^d |B_1| Γ(1 - κ d/2)`` (``κ < 2/d``)."""
    if not 0.0 < kappa < 2.0 / dim:
        raise ValueError(f"softness: κ in (0, {2.0 / dim:.4g}) in dimension {dim}")
    return sigma**dim * unit_ball(dim) * math.gamma(1.0 - kappa * dim / 2.0)


def saddlepoint_intensity(beta: float, g: float) -> float:
    """The Poisson–saddlepoint approximation of the intensity of a Gibbs process of pair
    interaction (Baddeley & Nair 2012), ``λ = β e^{-λ G}``: ``W(β G)/G`` (``β`` at ``G = 0``)."""
    if g <= 0.0:
        return float(beta)
    return float(lambertw(beta * g).real / g)


def saddlepoint_beta(intensity: float, g: float) -> float:
    """The activity whose approximate intensity is ``intensity``: ``β = λ e^{λ G}``."""
    return float(intensity * math.exp(intensity * max(g, 0.0)))


def soft_core_cutoff(sigma: float, kappa: float, tol: float = 1e-3) -> float:
    """The distance beyond which the soft core is below ``tol``: ``σ tol^{-κ/2}``."""
    return sigma * tol ** (-kappa / 2.0)


@njit(cache=True)
def _log_psi(d, kind, radii, log_gammas, sigma, inv_kappa2, cutoff):
    """``-Ψ(d)`` of the pair potential (``-inf`` within a hard core)."""
    if kind == 0:  # steps
        for k in range(radii.shape[0]):
            if d < radii[k]:
                return log_gammas[k]
        return 0.0
    if d >= cutoff:  # soft core, truncated
        return 0.0
    if d <= 0.0:
        return -np.inf
    return -((sigma / d) ** inv_kappa2)


@njit(cache=True)
def _log_papangelou(points, n, x, skip, lengths, periodic, kind, radii, log_gammas, sigma,
                    inv_kappa2, cutoff):  # fmt: skip
    out = 0.0
    for i in range(n):
        if i == skip:
            continue
        d2 = 0.0
        for a in range(points.shape[1]):
            d = points[i, a] - x[a]
            if periodic:
                d -= lengths[a] * math.floor(d / lengths[a] + 0.5)
            d2 += d * d
        out += _log_psi(math.sqrt(d2), kind, radii, log_gammas, sigma, inv_kappa2, cutoff)
        if out == -np.inf:
            return out
    return out


@njit(cache=True)
def _pairwise_chain(points, n, lower, lengths, log_beta, periodic, kind, radii, log_gammas,
                    sigma, inv_kappa2, cutoff, u):  # fmt: skip
    """Birth–death proposals for a Gibbs process of pair potential (Geyer & Møller 1994)."""
    log_volume = 0.0
    for a in range(lengths.shape[0]):
        log_volume += math.log(lengths[a])
    dim = lengths.shape[0]
    x = np.empty(dim)
    for s in range(u.shape[0]):
        if u[s, 0] < 0.5:  # a birth
            for a in range(dim):
                x[a] = lower[a] + u[s, 1 + a] * lengths[a]
            lp = _log_papangelou(points, n, x, -1, lengths, periodic, kind, radii, log_gammas,
                                 sigma, inv_kappa2, cutoff)  # fmt: skip
            if lp == -np.inf:
                continue
            if math.log(u[s, dim + 1]) < log_beta + log_volume + lp - math.log(n + 1):
                if n == points.shape[0]:
                    grown = np.empty((2 * points.shape[0] + 16, dim))
                    grown[:n] = points[:n]
                    points = grown
                points[n] = x
                n += 1
        elif n > 0:  # a death
            i = min(int(u[s, 1] * n), n - 1)
            lp = _log_papangelou(points, n, points[i], i, lengths, periodic, kind, radii,
                                 log_gammas, sigma, inv_kappa2, cutoff)  # fmt: skip
            if math.log(u[s, dim + 1]) + log_beta + log_volume + lp < math.log(n):
                points[i] = points[n - 1]
                n -= 1
    return points, n


def gibbs(rng: np.random.Generator, lower, upper, beta: float, *, potential: str = "steps",
          radii=(1.0,), gammas=(0.0,), sigma: float = 1.0, kappa: float = 0.5,
          periodic: bool = True, sweeps: int = 60) -> np.ndarray:  # fmt: skip
    """A Gibbs process of pair potential of activity ``beta`` in the box ``[lower, upper]``
    (2 or 3 coordinates): ``steps`` (the multiscale Strauss process: the factor ``gammas[k]``
    for each pair at a distance in ``[radii[k-1], radii[k])``; a hard core when
    ``gammas[0] = 0``) or ``soft_core`` (``(σ/r)^{2/κ}``), by ``sweeps`` times the expected
    number of points of birth–death proposals, from an empty pattern."""
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    dim = len(lengths)
    if potential not in POTENTIALS:
        raise ValueError(f"potential: one of {', '.join(POTENTIALS)}, got {potential!r}")
    radii = np.asarray(radii, dtype=float).reshape(-1)
    gammas = np.asarray(gammas, dtype=float).reshape(-1)
    if potential == "steps":
        if len(radii) != len(gammas) or len(radii) == 0:
            raise ValueError("interaction_radii and interactions: as many, at least one")
        if np.any(np.diff(radii) <= 0) or radii[0] <= 0:
            raise ValueError("interaction_radii: positive and increasing")
        if np.any(gammas < 0) or np.any(gammas > 1):
            raise ValueError("interactions: each γ in [0, 1] (the process must be stable)")
        if np.any(gammas[1:] == 0.0):
            raise ValueError("interactions: a hard core (γ = 0) only for the first step")
        g = steps_integral(radii, gammas, dim)
        cutoff = float(radii[-1])
        kind = 0
    else:
        g = soft_core_integral(sigma, kappa, dim)
        cutoff = soft_core_cutoff(sigma, kappa)
        kind = 1
    if periodic and cutoff >= 0.5 * float(np.min(lengths)):
        raise ValueError("gibbs: the range of the interaction must be below half the box")
    log_gammas = np.where(gammas > 0, np.log(np.where(gammas > 0, gammas, 1.0)), -np.inf)
    mean = saddlepoint_intensity(beta, g) * float(np.prod(lengths))
    steps = int(max(sweeps * max(mean, 10.0), 2000))
    points, n = np.empty((max(int(2 * mean) + 16, 16), dim)), 0
    for begin in range(0, steps, 200_000):
        u = rng.random((min(200_000, steps - begin), dim + 2))
        points, n = _pairwise_chain(points, n, lower, lengths, math.log(beta), bool(periodic),
                                    kind, radii, log_gammas, float(sigma), 2.0 / kappa,
                                    float(cutoff), u)  # fmt: skip
    return np.array(points[:n])


@njit(cache=True)
def _count_within(points, n, x, skip, r2, lengths, periodic, out_idx):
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
        if d2 < r2:
            out_idx[count] = i
            count += 1
    return count


@njit(cache=True)
def _saturation_log_lambda(points, n, x, skip, r2, lengths, periodic, log_gamma, sat, idx,
                           idx2):  # fmt: skip
    """``log λ(x | pattern) - log β`` of the saturation process: ``log γ (min(s, t(x)) +
    Σ_{j ~ x} (min(s, t_j + 1) - min(s, t_j)))``, ``t_j`` counted without ``x``."""
    t = _count_within(points, n, x, skip, r2, lengths, periodic, idx)
    total = min(sat, t)
    for k in range(t):
        j = idx[k]
        tj = _count_within(points, n, points[j], j, r2, lengths, periodic, idx2)
        if skip >= 0:  # x is points[skip], counted among the neighbours of j: take it out
            tj -= 1
        total += min(sat, tj + 1) - min(sat, tj)
    return total * log_gamma


@njit(cache=True)
def _saturation_chain(points, n, lower, lengths, log_beta, radius, log_gamma, sat, periodic,
                      u):  # fmt: skip
    log_volume = 0.0
    for a in range(lengths.shape[0]):
        log_volume += math.log(lengths[a])
    dim = lengths.shape[0]
    x = np.empty(dim)
    r2 = radius * radius
    for s in range(u.shape[0]):
        idx = np.empty(max(points.shape[0], n + 1), np.int64)
        idx2 = np.empty(max(points.shape[0], n + 1), np.int64)
        if u[s, 0] < 0.5:
            for a in range(dim):
                x[a] = lower[a] + u[s, 1 + a] * lengths[a]
            lp = _saturation_log_lambda(points, n, x, -1, r2, lengths, periodic, log_gamma, sat,
                                        idx, idx2)  # fmt: skip
            if math.log(u[s, dim + 1]) < log_beta + log_volume + lp - math.log(n + 1):
                if n == points.shape[0]:
                    grown = np.empty((2 * points.shape[0] + 16, dim))
                    grown[:n] = points[:n]
                    points = grown
                points[n] = x
                n += 1
        elif n > 0:
            i = min(int(u[s, 1] * n), n - 1)
            lp = _saturation_log_lambda(points, n, points[i], i, r2, lengths, periodic,
                                        log_gamma, sat, idx, idx2)  # fmt: skip
            if math.log(u[s, dim + 1]) + log_beta + log_volume + lp < math.log(n):
                points[i] = points[n - 1]
                n -= 1
    return points, n


def saturation(rng: np.random.Generator, lower, upper, beta: float, gamma: float,
               radius: float, saturation: int, *, periodic: bool = True,
               sweeps: int = 60) -> np.ndarray:  # fmt: skip
    """Geyer's saturation process of activity ``beta`` in the box ``[lower, upper]``: the
    density ``β^n Π_i γ^{min(s, t_i)}``, ``t_i`` the neighbours of ``x_i`` within ``radius``
    (``γ > 1`` clusters, ``γ < 1`` repels), by birth and death from an empty pattern."""
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    if gamma <= 0.0:
        raise ValueError("interaction: γ > 0 for the saturation process")
    if int(saturation) < 1:
        raise ValueError("saturation: at least 1")
    if periodic and radius >= 0.5 * float(np.min(lengths)):
        raise ValueError("saturation: the range of the interaction must be below half the box")
    dim = len(lengths)
    volume = float(np.prod(lengths))
    mean = beta * volume * (max(gamma, 1.0) ** min(int(saturation), 3))
    steps = int(max(sweeps * max(beta * volume, 10.0), 2000))
    points, n = np.empty((max(int(2 * mean) + 16, 16), dim)), 0
    for begin in range(0, steps, 100_000):
        u = rng.random((min(100_000, steps - begin), dim + 2))
        points, n = _saturation_chain(
            points,
            n,
            lower,
            lengths,
            math.log(beta),
            float(radius),
            math.log(gamma),
            int(saturation),
            bool(periodic),
            u,
        )
    return np.array(points[:n])


def kernel_correlation(r, alpha: float, kernel: str = "gaussian", nu: float = 1.0,
                       dim: int = 3) -> np.ndarray:  # fmt: skip
    """``C(r)/ρ`` of a determinantal kernel: Gaussian ``e^{-(r/α)²}``, Whittle–Matérn
    ``2^{1-ν}/Γ(ν) (r/α)^ν K_ν(r/α)``, Cauchy ``(1 + (r/α)²)^{-ν - d/2}``."""
    r = np.asarray(r, dtype=float)
    x = r / alpha
    if kernel == "gaussian":
        return np.exp(-x * x)
    if kernel == "whittle_matern":
        with np.errstate(invalid="ignore", divide="ignore"):
            out = 2.0 ** (1.0 - nu) / gamma_function(nu) * x**nu * kv(nu, x)
        return np.where(x > 0, out, 1.0)
    if kernel == "cauchy":
        return (1.0 + x * x) ** (-nu - dim / 2.0)
    raise ValueError(f"kernel: one of {', '.join(KERNELS)}, got {kernel!r}")


def kernel_pair_correlation(r, alpha: float, kernel: str = "gaussian", nu: float = 1.0,
                            dim: int = 3) -> np.ndarray:  # fmt: skip
    """The pair correlation of a stationary determinantal process, ``1 - (C(r)/ρ)²``."""
    return 1.0 - kernel_correlation(r, alpha, kernel, nu, dim) ** 2


def spectral_density(omega, intensity: float, alpha: float, kernel: str = "gaussian",
                     nu: float = 1.0, dim: int = 3) -> np.ndarray:  # fmt: skip
    """The Fourier transform ``φ(ω) = ∫ C(h) e^{-2πi ω·h} dh`` of a kernel at ``|ω|``."""
    w = np.asarray(omega, dtype=float)
    if kernel == "gaussian":
        return (
            intensity * (math.sqrt(math.pi) * alpha) ** dim * np.exp(-((math.pi * alpha * w) ** 2))
        )
    if kernel == "whittle_matern":
        c = intensity * gamma_function(nu + dim / 2.0) * (2.0 * math.sqrt(math.pi) * alpha) ** dim
        return c / (
            gamma_function(nu) * (1.0 + (2.0 * math.pi * alpha * w) ** 2) ** (nu + dim / 2.0)
        )
    if kernel == "cauchy":
        x = 2.0 * math.pi * alpha * w
        c = (
            intensity
            * (math.sqrt(math.pi) * alpha) ** dim
            * 2.0 ** (1.0 - nu)
            / gamma_function(nu + dim / 2.0)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            val = c * x**nu * kv(nu, x)
        return np.where(x > 0, val, intensity * (math.sqrt(math.pi) * alpha) ** dim
                        * gamma_function(nu) / gamma_function(nu + dim / 2.0))  # fmt: skip
    raise ValueError(f"kernel: one of {', '.join(KERNELS)}, got {kernel!r}")


def kernel_max_range(intensity: float, kernel: str = "gaussian", nu: float = 1.0,
                     dim: int = 3) -> float:  # fmt: skip
    """The largest range ``α`` of a determinantal kernel of intensity ``ρ``: where its
    spectral density reaches 1 at ``ω = 0``."""
    if kernel == "gaussian":
        return dpp_max_range(intensity, dim)
    if kernel == "whittle_matern":
        return (gamma_function(nu) / (gamma_function(nu + dim / 2.0) * intensity)) ** (
            1.0 / dim
        ) / (2.0 * math.sqrt(math.pi))
    if kernel == "cauchy":
        return (gamma_function(nu + dim / 2.0) / (gamma_function(nu) * intensity)) ** (
            1.0 / dim
        ) / math.sqrt(math.pi)
    raise ValueError(f"kernel: one of {', '.join(KERNELS)}, got {kernel!r}")


def _frequency_cut(intensity: float, alpha: float, kernel: str, nu: float, dim: int,
                   volume: float) -> float:  # fmt: skip
    """The radius of frequencies beyond which the kept waves number less than 0.5 % of the
    points on average (the tail of the spectral density times the volume): the intensity is
    then at most that low, the waves left out being the shortest."""
    w = np.geomspace(1e-3, 1e3, 4001) / alpha
    area = dim * unit_ball(dim) * w ** (dim - 1)  # the surface of the sphere of radius w
    dens = spectral_density(w, intensity, alpha, kernel, nu, dim) * area * volume
    tail = np.concatenate([np.cumsum((dens[1:] * np.diff(w))[::-1])[::-1], [0.0]])
    beyond = np.flatnonzero(tail < 0.005 * intensity * volume)
    return float(w[beyond[0]]) if beyond.size else float(w[-1])


def determinantal(rng: np.random.Generator, lower, upper, intensity: float, alpha: float, *,
                  kernel: str = "gaussian", nu: float = 1.0,
                  max_points: int = 20000) -> np.ndarray:  # fmt: skip
    """The determinantal process of a stationary kernel (Gaussian, Whittle–Matérn or Cauchy)
    of intensity ``intensity`` and range ``alpha`` on the periodic box ``[lower, upper]``, by
    the spectral algorithm (each wave of the box kept with the probability of its eigenvalue
    ``φ(k/L)``)."""
    if kernel == "gaussian":
        return determinantal_gaussian(rng, lower, upper, intensity, alpha, max_points=max_points)
    lower = np.asarray(lower, dtype=float)
    lengths = np.asarray(upper, dtype=float) - lower
    dim = len(lengths)
    top = kernel_max_range(intensity, kernel, nu, dim)
    if not 0.0 < alpha <= top * (1.0 + 1e-12):
        raise ValueError(f"range: in (0, {top:.6g}] for an intensity {intensity:g} (the "
                         "largest range of the kernel)")  # fmt: skip
    cut = _frequency_cut(intensity, alpha, kernel, nu, dim, float(np.prod(lengths)))
    ranges = [np.arange(-math.ceil(cut * L), math.ceil(cut * L) + 1) for L in lengths]
    if math.prod(len(r) for r in ranges) > 4_000_000:
        raise ValueError("determinantal: too many frequencies (a smaller box or a larger ν)")
    grids = np.meshgrid(*ranges, indexing="ij")
    k = np.stack([g.ravel() for g in grids], axis=1).astype(float)
    omega = np.sqrt(np.sum((k / lengths) ** 2, axis=1))
    eig = np.minimum(spectral_density(omega, intensity, alpha, kernel, nu, dim), 1.0)
    kept = k[rng.random(len(eig)) < eig]
    return _project(rng, lower, lengths, kept, max_points)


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
