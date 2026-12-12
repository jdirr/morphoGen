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

from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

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


def _steepest(grad: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """``∇f ∂W/∂p`` for p = (u, v, w, G_xx, G_xy, G_xz, G_yx, ..., G_zz) (n x 12)."""
    sd = np.empty((len(xi), 12))
    sd[:, :3] = grad
    for i in range(3):
        sd[:, 3 + 3 * i : 6 + 3 * i] = grad[:, i, None] * xi
    return sd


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
    it ``converged`` and its zero-normalized cross-correlation ``zncc`` (1: a perfect
    match)."""

    points: np.ndarray
    displacement: np.ndarray
    gradient: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    zncc: np.ndarray
    subset: int


def _check_inside(points, m: int, shape) -> None:
    reach = m + REACH
    if np.any(points - reach < 0) or np.any(points + reach >= np.asarray(shape)):
        raise ValueError(
            f"points: each subset and the {REACH} voxels around it (the reach of "
            "the derivatives of the reference) lie inside the image"
        )


class _Reference:
    def __init__(self, f: np.ndarray):
        self.f = f
        self.grad = np.stack(
            [ndimage.correlate1d(f, _DERIVATIVE, axis=a, mode="nearest") for a in range(3)], axis=-1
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
    method with the affine shape function. ``initial``: displacements to start from (one,
    or one per point; zero by default); ``search`` > 0: start from the peak of the
    cross-correlation within ``± search`` voxels instead."""
    f = _array(reference)
    g = _array(deformed)
    if f.shape != g.shape:
        raise ValueError("the two images have the same shape")
    m = _half(subset)
    if points is None:
        points = grid_points(f.shape, subset, step or subset)
    points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    _check_inside(points, m, f.shape)
    start = (
        np.zeros((len(points), 3))
        if initial is None
        else np.broadcast_to(np.asarray(initial, dtype=float), (len(points), 3)).astype(float)
    )
    ref = _Reference(f)
    coef = ndimage.spline_filter(g, order=3, mode="mirror")
    xi = _offsets(m)
    out_u = np.zeros((len(points), 3))
    out_g = np.zeros((len(points), 3, 3))
    its = np.zeros(len(points), dtype=np.int64)
    ok = np.zeros(len(points), dtype=bool)
    zncc = np.zeros(len(points))
    for n, c in enumerate(points):
        sl = tuple(slice(c[a] - m, c[a] + m + 1) for a in range(3))
        f_sub = f[sl]
        fv = f_sub.ravel()
        fm = fv.mean()
        df = np.sqrt(np.sum((fv - fm) ** 2))
        if df == 0.0:
            continue
        sd = _steepest(ref.grad[sl].reshape(-1, 3), xi)
        hess = sd.T @ sd
        u0 = start[n]
        if search > 0:
            u0 = _cross_correlation(f_sub, g, c, m, int(search)).astype(float)
        a = _warp(np.concatenate([u0, np.zeros(9)]))
        for it in range(1, int(maxiter) + 1):
            coords = c[:, None] + a[:3, :3] @ xi.T + a[:3, 3, None]
            gv = ndimage.map_coordinates(coef, coords, order=3, mode="mirror", prefilter=False)
            gm = gv.mean()
            dg = np.sqrt(np.sum((gv - gm) ** 2))
            if dg == 0.0:
                break
            e = (fv - fm) - (df / dg) * (gv - gm)
            dp = -np.linalg.solve(hess, sd.T @ e)
            a = a @ np.linalg.inv(_warp(dp))
            its[n] = it
            if np.sqrt(np.sum(dp[:3] ** 2) + m * m * np.sum(dp[3:] ** 2)) < tol:
                ok[n] = True
                break
        p = _params(a)
        out_u[n] = p[:3]
        out_g[n] = p[3:].reshape(3, 3)
        coords = c[:, None] + a[:3, :3] @ xi.T + a[:3, 3, None]
        gv = ndimage.map_coordinates(coef, coords, order=3, mode="mirror", prefilter=False)
        dg = np.sqrt(np.sum((gv - gv.mean()) ** 2))
        zncc[n] = float(np.sum((fv - fm) * (gv - gv.mean())) / (df * dg)) if dg else 0.0
    return Registration(
        points=points,
        displacement=out_u,
        gradient=out_g,
        iterations=its,
        converged=ok,
        zncc=zncc,
        subset=2 * m + 1,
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


def noise_floor(
    reference,
    noise_sd: float,
    points=None,
    *,
    subset: int = 31,
    step: int | None = None,
    noisy_images: int = 2,
) -> np.ndarray:
    """The noise floor of the three components (voxels) that a white noise of standard
    deviation ``noise_sd`` (grey levels) in ``noisy_images`` of the two images (1 or 2)
    gives the subsets of ``subset`` voxels around ``points`` of the ``reference``, to first
    order: the root mean square over the subsets of ``sqrt(noisy_images) σ_n
    sqrt([H^{-1}]_ii)``."""
    if int(noisy_images) not in (1, 2):
        raise ValueError("noisy_images: 1 or 2")
    f = _array(reference)
    m = _half(subset)
    if points is None:
        points = grid_points(f.shape, subset, step or subset)
    points = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    _check_inside(points, m, f.shape)
    ref = _Reference(f)
    xi = _offsets(m)
    var = np.zeros((len(points), 3))
    for n, c in enumerate(points):
        sl = tuple(slice(c[a] - m, c[a] + m + 1) for a in range(3))
        sd = _steepest(ref.grad[sl].reshape(-1, 3), xi)
        var[n] = np.diag(np.linalg.inv(sd.T @ sd))[:3]
    return float(noise_sd) * np.sqrt(int(noisy_images) * var.mean(axis=0))
