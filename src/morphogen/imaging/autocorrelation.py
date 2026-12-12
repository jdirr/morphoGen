"""The texture of grey images for digital volume correlation: the radial autocorrelation
of the grey levels, its lengths and the volume over which they settle (Tong et al. 2026,
main text and Supplementary Material S1-S2).

**Autocorrelation** (S1). On a region ``Ω`` of ``N`` voxels the grey levels less their
mean, ``Ĩ = I - Ī`` (zero outside ``Ω``), give

    AC(r) = Σ_x Ĩ(x) Ĩ(x + r) / Σ_x Ĩ(x)^2,

computed by the theorem of Wiener and Khinchin on the region padded with zeros to at least
``2 s_i - 1`` samples along each axis (``s_i`` its edge), so that the correlation is linear,
not circular. ``AC(0) = 1``; it is negative where the structure is anti-correlated. As
written it is not divided by the number of pairs at each lag (a biased estimator, as in
the paper); ``normalization="pairs"`` divides by it, ``AC(r) = [Σ Ĩ Ĩ(+r) / n(r)] / [Σ Ĩ^2 /
N]`` with ``n(r) = Π (s_i - |r_i|)``, the estimator of the covariance of a stationary
medium. Its radial curve averages the lags in the shells ``k <= |r| < k + 1`` (voxels; the
caveat of the paper: a shell of an image of anisotropic voxels mixes distances), with their
standard deviation, the spread over the directions (``± 1 σ``). The paper labels a shell by
its lower edge ``k`` (S4: ``r_bin = floor(|r|)``); its lags reach ``k + 1``, their mean
radius (``radii``) lies about half a voxel beyond, and the lengths read on the edges are
shorter by about that much than those of the curve itself (``on="radii"``).

**Lengths** (main text, Table 1). The first lags at which the mean curve falls to ``1/e``
(the feature size), ``0.10`` (the mesoscale) and ``0.01`` (the far tail, a diagnostic of
drift and of long-range correlation). The paper reads them on the discrete lags for its RVE
(S2.1: the first lag at or below the threshold, ``interpolate=False``) and quotes them to a
tenth of a voxel in its tables; by default they are interpolated linearly between the two
lags that bracket the threshold.

**Representative volume of the texture** (S2). Cubic regions of growing edges about one
centre; the lengths of each; a window of ``w = 4`` consecutive regions is stable when the
coefficient of variation of its lengths (sample standard deviation over mean) is at most
``ε`` (0.05, 0.10 and 0.20 for the three thresholds) or their standard deviation at most
``Δ = 0.5`` voxel. The representative volume of a threshold is the smallest region from
which every later window is stable too: the first region of the first such window (the
smallest regions of the paper's Table S1 are its first regions). It is the volume over
which the texture settles, not that of a property (:mod:`morphogen.rve`).

**Subsets.** The paper chose its subsets in proportion to the feature size: over its
datasets, ``subset ≈ 7.14 L_{1/e} + 23.7`` voxels (Fig. 24a, ``R^2 = 0.66``;
:func:`subset_size`).

Tong, Z. et al. (2026). Digital volume correlation challenge 2.0: an open, multimodal
benchmark dataset. *Exp. Mech.* doi:10.1007/s11340-026-01385-0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft

from morphogen.image import VoxelImage

#: The thresholds of the lengths: the feature size, the mesoscale and the far tail
THRESHOLDS = {"feature": 1.0 / math.e, "mesoscale": 0.10, "far_tail": 0.01}
#: The tolerances on the coefficient of variation of the lengths, per threshold (S2.2)
TOLERANCES = {"feature": 0.05, "mesoscale": 0.10, "far_tail": 0.20}
#: The absolute tolerance on the standard deviation of the lengths (voxels, S2.2)
ABSOLUTE = 0.5
#: The slope and intercept of the subsets against the feature size (Fig. 24a)
SUBSET_FIT = (7.14, 23.7)


def _data(image) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(image, VoxelImage):
        return np.asarray(image.data, dtype=np.float64), np.asarray(image.spacing, float)
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError("an image of three dimensions")
    return arr, np.ones(3)


@dataclass
class RadialAutocorrelation:
    """The radial autocorrelation of an image: the ``lags`` of the shells (voxels, or
    lengths for ``physical``), the ``mean`` and the standard deviation ``std`` of the
    autocorrelation over the lags of each shell, and their ``counts``."""

    lags: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    counts: np.ndarray
    radii: np.ndarray
    physical: bool = False
    info: dict = field(default_factory=dict)

    def length(self, threshold: float, *, interpolate: bool = True, on: str = "lags") -> float:
        """The lag at which the mean curve first falls to ``threshold``: interpolated
        between the two lags around it, or the first lag at or below it; nan if it does not
        within the lags. ``on="radii"``: read on the mean radii of the shells."""
        if on not in ("lags", "radii"):
            raise ValueError('on: "lags" or "radii"')
        x = self.lags if on == "lags" else self.radii
        below = np.flatnonzero(self.mean <= float(threshold))
        if not len(below):
            return math.nan
        k = int(below[0])
        if not interpolate or k == 0:
            return float(x[k])
        a, b = self.mean[k - 1], self.mean[k]
        t = (a - float(threshold)) / (a - b) if a != b else 0.0
        return float(x[k - 1] + t * (x[k] - x[k - 1]))

    def lengths(
        self, thresholds=None, *, interpolate: bool = True, on: str = "lags"
    ) -> dict[str, float]:
        """The lengths of the thresholds (:data:`THRESHOLDS` by default)."""
        thresholds = THRESHOLDS if thresholds is None else thresholds
        return {k: self.length(v, interpolate=interpolate, on=on) for k, v in thresholds.items()}


def _region(data: np.ndarray, roi) -> np.ndarray:
    if roi is None:
        return data
    if isinstance(roi, tuple) and all(isinstance(s, slice) for s in roi):
        return data[roi]
    start, stop = (np.asarray(v, dtype=int) for v in roi)
    return data[tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))]


def autocorrelation(
    image,
    *,
    roi=None,
    max_lag: int | None = None,
    physical: bool = False,
    normalization: str = "paper",
) -> RadialAutocorrelation:
    """The radial autocorrelation of the grey levels of ``image`` over a region (``roi``:
    slices, or a pair ``(start, stop)`` of voxel indices; the whole image by default), up
    to ``max_lag`` voxels (the largest complete shell, ``min(s_i) - 1``, by default), in
    shells of one voxel (or of the smallest spacing, the lags in lengths, for
    ``physical``). ``normalization``: ``"paper"`` (the sums of products over that at zero
    lag) or ``"pairs"`` (each sum over its number of pairs)."""
    if normalization not in ("paper", "pairs"):
        raise ValueError('normalization: "paper" or "pairs"')
    data, spacing = _data(image)
    region = _region(data, roi)
    s = np.asarray(region.shape)
    if np.any(s < 2):
        raise ValueError("roi: at least two voxels along each axis")
    centred = region - region.mean()
    shape = [sfft.next_fast_len(int(2 * n - 1), real=True) for n in s]
    spectrum = sfft.rfftn(centred, shape, workers=-1)
    corr = sfft.irfftn(spectrum * np.conj(spectrum), shape, workers=-1)
    zero = float(corr[0, 0, 0])
    if zero <= 0.0:
        raise ValueError("the image is uniform over the region")
    kmax = int(min(s) - 1) if max_lag is None else int(min(int(max_lag), max(s) - 1))
    reach = np.minimum(kmax, s - 1)
    step = float(spacing.min()) if physical else 1.0
    lags = []
    for a in range(2):
        r = np.arange(-reach[a], reach[a] + 1)
        lags.append(r)
    lx, ly = np.meshgrid(lags[0], lags[1], indexing="ij")
    ix, iy = np.mod(lx, shape[0]), np.mod(ly, shape[1])
    n_bins = math.floor(kmax * (float(spacing.max()) / step if physical else 1.0)) + 2
    sums = np.zeros(n_bins)
    squares = np.zeros(n_bins)
    weights = np.zeros(n_bins)
    radii = np.zeros(n_bins)
    total = int(s.prod())
    for z in range(int(reach[2]) + 1):  # the half space of positive z lags, by symmetry
        plane = corr[ix, iy, z] / zero
        if normalization == "pairs":
            pairs = (s[0] - np.abs(lx)) * (s[1] - np.abs(ly)) * (s[2] - z)
            plane = plane * total / pairs
        if physical:
            r = np.sqrt((lx * spacing[0]) ** 2 + (ly * spacing[1]) ** 2 + (z * spacing[2]) ** 2)
            bins = np.floor(r / step + 1e-9).astype(np.int64)
        else:
            r = np.sqrt(lx**2 + ly**2 + z * z)
            bins = np.floor(r + 1e-9).astype(np.int64)
        keep = bins <= (kmax if not physical else n_bins - 1)
        w = 1.0 if z == 0 else 2.0
        b, v = bins[keep], plane[keep]
        radii += w * np.bincount(b, r[keep], n_bins)
        sums += w * np.bincount(b, v, n_bins)
        squares += w * np.bincount(b, v * v, n_bins)
        weights += w * np.bincount(b, None, n_bins)
    if physical:
        limit = kmax * float(spacing.min()) / step
        used = (weights > 0) & (np.arange(n_bins) <= limit)
    else:
        used = np.arange(n_bins) <= kmax
    k = np.flatnonzero(used)
    mean = sums[k] / weights[k]
    var = np.maximum(squares[k] / weights[k] - mean**2, 0.0)
    return RadialAutocorrelation(
        lags=k * step,
        mean=mean,
        std=np.sqrt(var),
        counts=weights[k],
        radii=radii[k] / weights[k],
        physical=bool(physical),
        info={"region": [int(v) for v in s], "normalization": normalization},
    )


@dataclass
class TextureRVE:
    """The representative volumes of the texture of an image (Tong et al. 2026, S2): the
    ``edges`` of the regions about ``centre`` (voxels), the ``lengths`` of each threshold in
    each region, the coefficients of variation ``cv`` and standard deviations ``sd`` of the
    windows of ``window`` regions (the window ``i`` ending at the region ``i``), and the
    edge of the representative region of each threshold (None when the lengths do not
    settle within the regions tried)."""

    edges: np.ndarray
    centre: np.ndarray
    lengths: dict[str, np.ndarray]
    cv: dict[str, np.ndarray]
    sd: dict[str, np.ndarray]
    rve: dict[str, int | None]
    window: int
    curves: list[RadialAutocorrelation] = field(default_factory=list, repr=False)


def _settled(values: np.ndarray, window: int, tolerance: float, absolute: float):
    """The coefficients of variation and the standard deviations of the windows, and the
    first index of the first window from which every window is stable (or None)."""
    n = len(values)
    cv = np.full(n, np.nan)
    sd = np.full(n, np.nan)
    stable = np.zeros(n, dtype=bool)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        if np.all(np.isfinite(w)):
            sd[i] = float(np.std(w, ddof=1))
            mu = float(np.mean(w))
            cv[i] = sd[i] / mu if mu > 0 else np.inf
            stable[i] = cv[i] <= tolerance or sd[i] <= absolute
    first = None
    for i in range(n - 1, window - 2, -1):  # the last run of stable windows
        if not stable[i]:
            break
        first = i
    return cv, sd, (None if first is None else first - window + 1)


def texture_rve(
    image,
    *,
    centre=None,
    start: int = 20,
    step: int = 10,
    stop: int | None = None,
    thresholds=None,
    tolerances=None,
    absolute: float = ABSOLUTE,
    window: int = 4,
    interpolate: bool = False,
    seed=None,
) -> TextureRVE:
    """The representative volume of the texture of ``image`` for each threshold (Tong et
    al. 2026, S2): cubic regions of edges ``start``, ``start + step``, ... (up to ``stop``,
    or the largest that fits) about ``centre`` (voxel indices: the centre of the image; a
    random one with room for the largest region with ``seed``), their lengths read on the
    discrete lags (``interpolate=False``, as the paper), and the stability of the windows
    of ``window`` regions (:data:`TOLERANCES`, ``absolute``)."""
    data, _ = _data(image)
    shape = np.asarray(data.shape)
    thresholds = THRESHOLDS if thresholds is None else dict(thresholds)
    tolerances = TOLERANCES if tolerances is None else dict(tolerances)
    largest = int(shape.min()) if stop is None else min(int(stop), int(shape.min()))
    edges = np.arange(int(start), largest + 1, int(step))
    if len(edges) < window:
        raise ValueError(f"start, step, stop: fewer than {window} regions fit in the image")
    if centre is None:
        if seed is None:
            centre = shape // 2
        else:
            half = edges[-1] // 2
            rng = np.random.default_rng(seed)
            centre = np.array([rng.integers(half, n - (edges[-1] - half) + 1) for n in shape])
    centre = np.asarray(centre, dtype=int)
    curves = []
    lengths = {k: np.full(len(edges), np.nan) for k in thresholds}
    for n, e in enumerate(edges):
        lo = centre - e // 2
        hi = lo + e
        if np.any(lo < 0) or np.any(hi > shape):
            edges = edges[:n]
            lengths = {k: v[:n] for k, v in lengths.items()}
            break
        curve = autocorrelation(data, roi=(lo, hi))
        curves.append(curve)
        for k, t in thresholds.items():
            lengths[k][n] = curve.length(t, interpolate=interpolate)
    cv, sd, rve = {}, {}, {}
    for k in thresholds:
        cv[k], sd[k], first = _settled(
            lengths[k], int(window), float(tolerances.get(k, 0.05)), float(absolute)
        )
        rve[k] = None if first is None else int(edges[first])
    return TextureRVE(
        edges=edges,
        centre=centre,
        lengths=lengths,
        cv=cv,
        sd=sd,
        rve=rve,
        window=int(window),
        curves=curves,
    )


def subset_size(feature_length: float) -> int:
    """The subset (voxels per edge, odd) of the fit of Tong et al. (2026, Fig. 24a) for a
    feature size ``L_{1/e}`` (voxels): ``7.14 L + 23.7``, to the nearest odd number."""
    a, b = SUBSET_FIT
    value = a * float(feature_length) + b
    return max(3, 2 * round((value - 1.0) / 2.0) + 1)
