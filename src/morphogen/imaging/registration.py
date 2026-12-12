"""Displacements measured between two images by local digital volume correlation, the
errors of a measurement and its noise floor in closed form: the checks of the synthetic
images, not a replacement for the codes of digital volume correlation.

**Subsets** (Tong et al. 2026, Eqs. 6-11). Around each point ``c`` of the reference ``f``,
a cubic subset of ``2M + 1`` voxels per edge is matched in the deformed image ``g`` by the
affine map ``W(ξ; p) = ξ + u + G ξ`` of its offsets ``ξ`` (twelve parameters ``p``, the
displacement ``u`` of the centre and its gradient ``G``) minimizing the zero-normalized sum
of squared differences

    C = Σ_ξ [ (f(c + ξ) - f_m) / Δf - (g(c + W(ξ; p)) - g_m) / Δg ]^2,

``f_m``, ``g_m`` the means and ``Δf``, ``Δg`` the root sums of squares of the deviations.
It is solved by the inverse compositional Gauss-Newton method (Baker & Matthews 2004; Pan,
Li & Tong 2013): the steepest-descent images ``∇f ∂W/∂p`` and the Hessian ``H`` are those
of the reference, computed once; each iteration solves ``H Δp = -Σ [∇f ∂W/∂p]^T [f - f_m -
(Δf / Δg)(g(c + W) - g_m)]`` and composes ``W(p) <- W(p) ∘ W(Δp)^{-1}``, until the update
``|Δu|`` plus ``M |ΔG|`` falls below ``tol``. ``g`` is interpolated by cubic B-splines,
``∇f`` by central differences of the fourth order. The start is an integer displacement:
given, or the peak of the cross-correlation of the subset over a search window, computed
by fast Fourier transforms (Eq. 6).

**Errors** (Eqs. 1-2; Supplementary Material S5). Against a known displacement, the
systematic bias is the mean error ``μ`` of each component, the noise floor its standard
deviation ``σ`` about that mean (``1 / N``), and ``u_rms = sqrt(|μ|^2 + |σ|^2)``.

**Noise floor in closed form.** For a white noise of standard deviation ``σ_n`` in each of
the two images, the error of the parameters is, to first order, ``H^{-1} Σ [∇f ∂W/∂p]^T
(n_f - n_g)``: its covariance is ``2 σ_n^2 H^{-1}`` (``σ_n^2 H^{-1}`` with the noise in one
image only), ``H`` the Hessian of the subset in grey levels. The noise floor of a
component over many subsets is the root mean square of its standard deviations
(:func:`noise_floor`), which a measurement on two images of the same structure with two
draws of the noise must give. The noise of the reference also enters its gradients, a term
of the second order (``σ_n^4 H^{-1} Q H^{-1}``, ``Q`` fixed by the subset and the stencil of
the derivatives: below one percent of the noise floor for the beads of the tests). The
derivatives of a subset reach two voxels beyond it, which lie in the image (on its faces, a
derivative would hold the voxel itself, correlated with its noise, and bias the subset).

Baker, S., Matthews, I. (2004). Lucas-Kanade 20 years on: a unifying framework. *Int. J.
Comput. Vis.* 56, 221-255.
Pan, B., Li, K., Tong, W. (2013). Fast, robust and accurate digital image correlation
calculation without redundant computations. *Exp. Mech.* 53, 1277-1289.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numba
import numpy as np
from scipy import fft as sfft
from scipy import ndimage, special

from morphogen import settings
from morphogen.image import VoxelImage

#: The derivative of the fourth order, as weights of ``ndimage.correlate1d``
_DERIVATIVE = np.array([1.0, -8.0, 0.0, 8.0, -1.0]) / 12.0


def _array(image) -> np.ndarray:
    data = image.data if isinstance(image, VoxelImage) else image
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("an image of three dimensions")
    return arr


def _half(subset: int) -> int:
    """The half width ``M`` of a subset of ``subset`` voxels per edge (an odd number; an
    even one spans ``2 (subset // 2) + 1``)."""
    if int(subset) < 3:
        raise ValueError("subset: at least 3 voxels")
    return int(subset) // 2


#: The voxels beyond a subset that the derivatives of the reference reach
REACH = 2


def grid_points(shape, subset: int, step: int, *, margin: int = REACH) -> np.ndarray:
    """The centres of subsets every ``step`` voxels, at least half a subset plus ``margin``
    voxels from the faces of an image of ``shape`` (voxel indices, n x 3): by default the
    two voxels that the derivatives of the reference reach beyond a subset."""
    m = _half(subset) + int(margin)
    axes = []
    for n in shape:
        if n - 1 - m < m:
            raise ValueError("subset: larger than the image")
        span = n - 1 - 2 * m
        k = span // int(step)
        first = m + (span - k * int(step)) // 2
        axes.append(first + int(step) * np.arange(k + 1))
    g = np.meshgrid(*axes, indexing="ij")
    return np.stack([a.ravel() for a in g], axis=1).astype(np.int64)


def _offsets(m: int) -> np.ndarray:
    r = np.arange(-m, m + 1, dtype=np.float64)
    g = np.meshgrid(r, r, r, indexing="ij")
    return np.stack([a.ravel() for a in g], axis=1)


def _first_moments(w: np.ndarray, r: np.ndarray) -> tuple[float, np.ndarray]:
    """``Σ w`` and ``Σ w ξ_j`` over a cubic subset, ``ξ`` its offsets ``r`` along each axis."""
    mx, my, mz = w.sum(axis=(1, 2)), w.sum(axis=(0, 2)), w.sum(axis=(0, 1))
    return float(mx.sum()), np.array([mx @ r, my @ r, mz @ r])


def _moments(w: np.ndarray, r: np.ndarray):
    """``Σ w``, ``Σ w ξ_j`` and ``Σ w ξ_j ξ_l`` over a cubic subset, by its marginals."""
    s0, s1 = _first_moments(w, r)
    r2 = r * r
    s2 = np.empty((3, 3))
    s2[0, 0] = w.sum(axis=(1, 2)) @ r2
    s2[1, 1] = w.sum(axis=(0, 2)) @ r2
    s2[2, 2] = w.sum(axis=(0, 1)) @ r2
    s2[0, 1] = s2[1, 0] = r @ w.sum(axis=2) @ r
    s2[0, 2] = s2[2, 0] = r @ w.sum(axis=1) @ r
    s2[1, 2] = s2[2, 1] = r @ w.sum(axis=0) @ r
    return s0, s1, s2


def _hessian(grad: np.ndarray, r: np.ndarray, weight=None) -> np.ndarray:
    """``Σ w (∇f ∂W/∂p)^T (∇f ∂W/∂p)`` of a subset (its gradients ``grad``, s x s x s x 3)
    for p = (u, v, w, G_xx, G_xy, G_xz, G_yx, ..., G_zz), from the moments of the products
    of the gradients: ``G_ij`` multiplies ``ξ_j`` in the component ``i``."""
    h = np.empty((12, 12))
    for i in range(3):
        for k in range(i, 3):
            w = grad[..., i] * grad[..., k]
            if weight is not None:
                w = w * weight
            s0, s1, s2 = _moments(w, r)
            for a, b in ((i, k), (k, i)):
                h[a, b] = s0
                h[a, 3 + 3 * b : 6 + 3 * b] = s1
                h[3 + 3 * a : 6 + 3 * a, b] = s1
                h[3 + 3 * a : 6 + 3 * a, 3 + 3 * b : 6 + 3 * b] = s2
    return h


def _projection(grad: np.ndarray, r: np.ndarray, e: np.ndarray) -> np.ndarray:
    """``(∇f ∂W/∂p)^T e`` of a subset."""
    b = np.empty(12)
    for i in range(3):
        s0, s1 = _first_moments(grad[..., i] * e, r)
        b[i] = s0
        b[3 + 3 * i : 6 + 3 * i] = s1
    return b


#: The smallest ratio of the extreme eigenvalues of the Hessian of a subset, its twelve
#: parameters scaled to displacements at its faces, for the subset to be matched
CONDITION = 1e-10


def _well_posed(hess: np.ndarray) -> bool:
    """Whether the Hessian of a subset determines its twelve parameters (its eigenvalues
    within :data:`CONDITION` of each other once the gradients are scaled to their reach)."""
    d = np.sqrt(np.maximum(np.diag(hess), 0.0))
    if np.any(d == 0.0) or not np.all(np.isfinite(hess)):
        return False
    scaled = hess / np.outer(d, d)
    eig = np.linalg.eigvalsh(scaled)
    return bool(eig[0] > CONDITION * eig[-1])


def _warp(p: np.ndarray) -> np.ndarray:
    a = np.eye(4)
    a[:3, :3] += p[3:].reshape(3, 3)
    a[:3, 3] = p[:3]
    return a


def _params(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a[:3, 3], (a[:3, :3] - np.eye(3)).ravel()])


@dataclass
class Registration:
    """Displacements measured at points: ``points`` (voxel indices), ``displacement`` (in
    voxels, x y z), the displacement ``gradient`` of each subset, its ``iterations``, whether
    it ``converged``, its zero-normalized cross-correlation ``zncc`` (1: a perfect match)
    and the ``hessian`` of its twelve parameters in grey levels (``(∇f ∂W/∂p)^T (∇f
    ∂W/∂p)``: the inverse of the covariance of the parameters, over the variance of the
    noise)."""

    points: np.ndarray
    displacement: np.ndarray
    gradient: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    zncc: np.ndarray
    subset: int
    hessian: np.ndarray | None = None

    @property
    def shape_parameters(self) -> np.ndarray:
        """The twelve parameters of each subset (n x 12): ``u`` then ``G`` by rows."""
        return np.concatenate([self.displacement, self.gradient.reshape(-1, 9)], axis=1)


def _check_inside(points, m: int, shape) -> None:
    reach = m + REACH
    if np.any(points - reach < 0) or np.any(points + reach >= np.asarray(shape)):
        raise ValueError(
            f"points: each subset and the {REACH} voxels around it (the reach of "
            "the derivatives of the reference) lie inside the image"
        )


def _gradient(f: np.ndarray) -> np.ndarray:
    return np.stack(
        [ndimage.correlate1d(f, _DERIVATIVE, axis=a, mode="nearest") for a in range(3)], axis=-1
    )


def _subset_gradient(f: np.ndarray, c, m: int) -> np.ndarray:
    """The gradients of the reference over the subset of half width ``m`` about ``c``, from
    the subset and the two voxels around it (no more memory than the subset)."""
    reach = m + REACH
    block = f[tuple(slice(c[a] - reach, c[a] + reach + 1) for a in range(3))]
    block = np.asarray(block, dtype=np.float64)
    inner = (slice(REACH, -REACH),) * 3
    return np.stack(
        [ndimage.correlate1d(block, _DERIVATIVE, axis=a, mode="nearest")[inner] for a in range(3)],
        axis=-1,
    )


def _cross_correlation(f_sub: np.ndarray, g: np.ndarray, centre, m: int, search: int):
    """The integer displacement of the peak of the cross-correlation of a subset over the
    window ``± search`` around its centre in ``g``."""
    w = m + search
    lo = np.asarray(centre) - w
    hi = np.asarray(centre) + w + 1
    pad = [(max(0, -lo[a]), max(0, hi[a] - g.shape[a])) for a in range(3)]
    sl = tuple(slice(max(0, lo[a]), min(g.shape[a], hi[a])) for a in range(3))
    window = np.pad(g[sl], pad, mode="edge")
    a = f_sub - f_sub.mean()
    b = window - window.mean()
    shape = [sfft.next_fast_len(window.shape[i] + a.shape[i] - 1) for i in range(3)]
    cc = sfft.irfftn(sfft.rfftn(b, shape) * np.conj(sfft.rfftn(a, shape)), shape)
    valid = cc[: 2 * search + 1, : 2 * search + 1, : 2 * search + 1]
    peak = np.unravel_index(int(np.argmax(valid)), valid.shape)
    return np.asarray(peak) - search


def _start(initial, n: int) -> np.ndarray:
    """The twelve starting parameters of each of ``n`` subsets."""
    out = np.zeros((n, 12))
    if initial is None:
        return out
    a = np.asarray(initial, dtype=float)
    if a.ndim == 1:
        a = np.broadcast_to(a, (n, a.shape[0]))
    if a.shape not in ((n, 3), (n, 12)):
        raise ValueError("initial: displacements (3) or the twelve parameters, one or per point")
    out[:, : a.shape[1]] = a
    return out


def register(
    reference,
    deformed,
    points=None,
    *,
    subset: int = 31,
    step: int | None = None,
    initial=None,
    search: int = 0,
    tol: float = 1e-4,
    maxiter: int = 50,
) -> Registration:
    """The displacements of the subsets of ``subset`` voxels per edge around ``points``
    (voxel indices; default: a grid every ``step`` voxels, ``subset`` by default) of the
    ``reference`` image in the ``deformed`` one, by the inverse compositional Gauss-Newton
    method with the affine shape function. ``initial``: displacements, or the twelve
    parameters ``(u, G)``, to start from (one, or one per point; zero by default);
    ``search`` > 0: start from the peak of the cross-correlation within ``± search`` voxels
    of the start instead."""
    f = _array(reference)
    g = _array(deformed)
    if f.shape != g.shape:
        raise ValueError("the two images have the same shape")
    m = _half(subset)
    if points is None:
        points = grid_points(f.shape, subset, step or subset)
    points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    _check_inside(points, m, f.shape)
    start = _start(initial, len(points))
    coef = ndimage.spline_filter(g, order=3, mode="mirror")
    r = np.arange(-m, m + 1, dtype=np.float64)
    xi = _offsets(m).T
    n_pts = len(points)
    params = np.zeros((n_pts, 12))
    hessians = np.zeros((n_pts, 12, 12))
    its = np.zeros(n_pts, dtype=np.int64)
    ok = np.zeros(n_pts, dtype=bool)
    zncc = np.zeros(n_pts)

    def match(n: int) -> None:
        c = points[n]
        sl = tuple(slice(c[a] - m, c[a] + m + 1) for a in range(3))
        f_sub = f[sl]
        fc = f_sub - f_sub.mean()
        df = np.sqrt(np.sum(fc**2))
        params[n] = start[n]
        if df == 0.0:
            return
        g_sub = _subset_gradient(f, c, m)
        hess = _hessian(g_sub, r)
        hessians[n] = hess
        if not _well_posed(hess):
            return  # a subset without texture along some direction: not matched
        p0 = start[n].copy()
        if search > 0:
            shift = np.rint(p0[:3]).astype(np.int64)
            p0[:3] = shift + _cross_correlation(f_sub, g, c + shift, m, int(search))
        a = _warp(p0)
        for it in range(1, int(maxiter) + 1):
            coords = c[:, None] + a[:3, :3] @ xi + a[:3, 3, None]
            gv = ndimage.map_coordinates(coef, coords, order=3, mode="mirror", prefilter=False)
            gv = gv.reshape(f_sub.shape)
            gc = gv - gv.mean()
            dg = np.sqrt(np.sum(gc**2))
            if dg == 0.0:
                break
            e = fc - (df / dg) * gc
            dp = -np.linalg.solve(hess, _projection(g_sub, r, e))
            a = a @ np.linalg.inv(_warp(dp))
            its[n] = it
            if np.sqrt(np.sum(dp[:3] ** 2) + m * m * np.sum(dp[3:] ** 2)) < tol:
                ok[n] = True
                break
        params[n] = _params(a)
        coords = c[:, None] + a[:3, :3] @ xi + a[:3, 3, None]
        gv = ndimage.map_coordinates(coef, coords, order=3, mode="mirror", prefilter=False)
        gc = gv.reshape(f_sub.shape) - gv.mean()
        dg = np.sqrt(np.sum(gc**2))
        zncc[n] = float(np.sum(fc * gc) / (df * dg)) if dg else 0.0

    threads = min(numba.get_num_threads(), n_pts)
    with settings.blas_on_one_thread():
        if threads > 1:
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(match, range(n_pts)))
        else:
            for n in range(n_pts):
                match(n)
    return Registration(
        points=points,
        displacement=params[:, :3].copy(),
        gradient=params[:, 3:].reshape(-1, 3, 3).copy(),
        iterations=its,
        converged=ok,
        zncc=zncc,
        subset=2 * m + 1,
        hessian=hessians,
    )


@dataclass
class DisplacementErrors:
    """The errors of measured displacements against the truth (in voxels): the systematic
    ``bias`` (the mean error of each component), the ``noise_floor`` (its standard deviation
    about the mean), their combination ``rms`` (``sqrt(|μ|^2 + |σ|^2)``) and the ``count``
    of points."""

    bias: np.ndarray
    noise_floor: np.ndarray
    rms: float
    count: int

    def to_dict(self) -> dict:
        return {
            "bias": self.bias.tolist(),
            "noise_floor": self.noise_floor.tolist(),
            "rms": self.rms,
            "count": self.count,
        }


def displacement_errors(measured, truth=0.0) -> DisplacementErrors:
    """The bias, noise floor and root-mean-square error of displacements (n x 3) against
    the ``truth`` (n x 3, or one vector; zero for a static pair) (Tong et al. 2026, Eqs.
    1-2 and S10)."""
    u = np.asarray(measured, dtype=float).reshape(-1, 3)
    err = u - np.broadcast_to(np.asarray(truth, dtype=float), u.shape)
    mu = err.mean(axis=0)
    sigma = err.std(axis=0)
    return DisplacementErrors(
        bias=mu,
        noise_floor=sigma,
        rms=float(np.sqrt(np.sum(mu**2) + np.sum(sigma**2))),
        count=len(u),
    )


def _censored(level, noise_sd: float, low: float, high: float):
    """The mean and the variance of ``clip(level + n, low, high)``, ``n`` a centred Gaussian
    (the censored normal law), and the probability that it is not clipped."""
    level = np.asarray(level, dtype=np.float64)
    sd = float(noise_sd)
    a = (float(low) - level) / sd
    b = (float(high) - level) / sd
    pa, pb = special.ndtr(a), special.ndtr(b)
    da = np.exp(-0.5 * a * a) / np.sqrt(2 * np.pi)
    db = np.exp(-0.5 * b * b) / np.sqrt(2 * np.pi)
    inside = pb - pa
    m1 = low * pa + high * (1 - pb) + level * inside + sd * (da - db)
    m2 = (
        low**2 * pa
        + high**2 * (1 - pb)
        + (level**2 + sd**2) * inside
        + sd * ((level + low) * da - (level + high) * db)
    )
    return m1, np.maximum(m2 - m1**2, 0.0), inside


def clipped_mean(level, noise_sd: float, low: float, high: float) -> np.ndarray:
    """The mean of ``clip(level + n, low, high)``: the level, pushed away from the bounds by
    the noise that they clip (``+ σ / sqrt(2 π)`` at ``low``, ``- σ / sqrt(2 π)`` at
    ``high``)."""
    if float(noise_sd) <= 0.0:
        return np.asarray(level, dtype=np.float64)
    return _censored(level, noise_sd, low, high)[0]


def clipped_variance(level, noise_sd: float, low: float, high: float) -> np.ndarray:
    """The variance of ``round(clip(level + n, low, high))``, ``n`` a centred Gaussian of
    standard deviation ``noise_sd``: the censored normal law, plus ``1/12`` for the rounding
    where it is not clipped."""
    level = np.asarray(level, dtype=np.float64)
    if float(noise_sd) <= 0.0:
        return np.zeros_like(level)
    _, var, inside = _censored(level, noise_sd, low, high)
    return var + inside / 12.0


def noise_floor(
    reference,
    noise_sd: float,
    points=None,
    *,
    subset: int = 31,
    step: int | None = None,
    noisy_images: int = 2,
    clip=None,
) -> np.ndarray:
    """The noise floor of the three components (voxels) that a white noise of standard
    deviation ``noise_sd`` (grey levels) in ``noisy_images`` of the two images (1 or 2)
    gives the subsets of ``subset`` voxels around ``points`` of the ``reference``, to first
    order: the root mean square over the subsets of the deviations ``[H^{-1} (n Σ v J J^T)
    H^{-1}]_ii^{1/2}``, ``v`` the variance of the noise of each voxel: ``noise_sd^2``, or,
    with ``clip = (low, high)``, that of the noise added to its grey level, clipped and
    rounded (:func:`clipped_variance`). Clipped, the noise also has a mean that depends on the
    level (:func:`clipped_mean`): where the levels are not only the two bounds, that changes
    the contrast other than affinely, which moves each subset by a fixed amount (``δp = H^{-1}
    J^T e``, ``e`` the residual of the expected image at zero displacement, with one noisy
    image); the spread of these shifts over the subsets is added in quadrature, as a
    measurement over the subsets counts it in its noise floor."""
    if int(noisy_images) not in (1, 2):
        raise ValueError("noisy_images: 1 or 2")
    f = _array(reference)
    m = _half(subset)
    if points is None:
        points = grid_points(f.shape, subset, step or subset)
    points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    _check_inside(points, m, f.shape)
    r = np.arange(-m, m + 1, dtype=np.float64)
    var = np.full((len(points), 3), np.nan)
    shift = np.full((len(points), 3), np.nan)
    for n, c in enumerate(points):
        sl = tuple(slice(c[a] - m, c[a] + m + 1) for a in range(3))
        grad = _subset_gradient(f, c, m)
        hess = _hessian(grad, r)
        if not _well_posed(hess):
            continue  # left out, as the measurement leaves it out
        shift[n] = 0.0
        if clip is None:
            cov = float(noise_sd) ** 2 * np.linalg.inv(hess)
        else:
            v = clipped_variance(f[sl], noise_sd, *clip)
            inv = np.linalg.inv(hess)
            cov = inv @ _hessian(grad, r, v) @ inv
            if int(noisy_images) == 1:
                fc = f[sl] - f[sl].mean()
                g = clipped_mean(f[sl], noise_sd, *clip)
                gc = g - g.mean()
                dg = np.sqrt(np.sum(gc**2))
                if dg > 0.0:
                    e = fc - np.sqrt(np.sum(fc**2)) / dg * gc
                    shift[n] = (-inv @ _projection(grad, r, e))[:3]
        var[n] = np.diag(cov)[:3]
    kept = np.isfinite(var[:, 0])
    if not kept.any():
        raise ValueError("no subset has the texture to be matched")
    return np.sqrt(int(noisy_images) * var[kept].mean(axis=0) + shift[kept].var(axis=0))
