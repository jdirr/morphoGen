"""Walls of directed energy deposition as built: the relief of their two faces, measured in a
scan, drawn at random with the same statistics, and what it does to the stiffness.

A wall one bead thick, built layer on layer by a laser and a nozzle of powder, is not the
plate of its drawing. Its thickness is that of the melt pool; its faces carry a ripple,
regular, whose period is a layer, or two where the travel is reversed at each layer (a layer
deposited one way is not the mirror of the next), and a random relief: streaks along the
layers, lumps of powder half melted. :class:`FaceRelief` describes one face,
:class:`DepositedWall` the wall:

* :meth:`DepositedWall.measured` identifies it from the positions of the faces of a wall
  straightened out of its scan (:meth:`morphogen.analysis.wall_scans.StraightenedWall.faces`);
* :meth:`DepositedWall.faces` draws two faces, periodic along and up the wall, and
  :meth:`DepositedWall.image` the voxels between them;
* :func:`section_moduli` gives, of any thickness map, the thicknesses of the plates of the same
  stiffness in tension and in bending, along the wall and up it, in closed form for waves long
  against the thickness; the voxels homogenized
  (:func:`~morphogen.homogenization.apparent.homogenize`) give them for any wave.

The random relief is a Gaussian field of covariance ``rms² exp(-r^p)``, ``r² = (x / along)² +
(z / up)²``, drawn by its spectrum on the periodic grid.

:data:`COUPONS_316L` holds the walls identified on coupons of 316L (Gonzalez-Val et al. 2021,
:mod:`morphogen.validation.ded_coupons`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FaceRelief:
    """The relief of a face (mm): the deviation ``rms`` of its random part, the lengths
    ``along`` and ``up`` over which its correlation falls to 1/e, and the exponent of the
    fall (1: exponential, rough at every scale; 2: Gaussian, smooth below these lengths); the
    amplitude ``ripple`` of its regular part, straight along the layers."""

    rms: float
    along: float
    up: float
    exponent: float = 1.0
    ripple: float = 0.0

    def __post_init__(self):
        if self.rms < 0 or self.ripple < 0:
            raise ValueError("FaceRelief: a deviation and a ripple of 0 or more")
        if not (self.along > 0 and self.up > 0):
            raise ValueError("FaceRelief: correlation lengths above 0")
        if not 0 < self.exponent <= 2:
            raise ValueError("FaceRelief: an exponent in ]0, 2]")

    def covariance(self, x, z) -> np.ndarray:
        """The covariance of the random part between points ``x`` apart along the wall and
        ``z`` up it."""
        r = np.hypot(np.asarray(x) / self.along, np.asarray(z) / self.up)
        return self.rms**2 * np.exp(-(r**self.exponent))

    def field(self, shape, spacing, rng) -> np.ndarray:
        """A draw of the random part on a periodic grid ``(along, up)``: white noise filtered by
        the root of the spectrum of the covariance (that of the grid, the negative values that
        the period leaves there set to 0 and the variance restored)."""
        lags = [h * np.minimum(np.arange(n), n - np.arange(n))
                for n, h in zip(shape, spacing, strict=True)]  # fmt: skip
        spectrum = np.fft.fft2(self.covariance(lags[0][:, None], lags[1][None, :])).real
        spectrum = np.clip(spectrum, 0.0, None)
        spectrum[0, 0] = 0.0  # the mean of the face is that of the wall
        total = spectrum.sum() / spectrum.size
        if not total > 0:
            return np.zeros(shape)
        noise = np.fft.fft2(rng.standard_normal(shape))
        return self.rms * np.fft.ifft2(noise * np.sqrt(spectrum / total)).real


@dataclass(frozen=True)
class DepositedWall:
    """A wall one bead thick as built (mm): its mean ``thickness``, the height ``layer`` of its
    layers, the number ``period`` of layers after which their ripple repeats (2 where the
    travel is reversed at each layer), the relief of its ``right`` and ``left`` faces, and the
    ``correlation`` of their random parts (positive where the wall thickens and thins, negative
    where it wanders)."""

    thickness: float
    layer: float
    right: FaceRelief
    left: FaceRelief
    period: int = 2
    correlation: float = 0.0

    def __post_init__(self):
        if not (self.thickness > 0 and self.layer > 0):
            raise ValueError("DepositedWall: a thickness and a layer above 0")
        if self.period < 1:
            raise ValueError("DepositedWall: a period of one layer or more")
        if not -1 <= self.correlation <= 1:
            raise ValueError("DepositedWall: a correlation in [-1, 1]")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> DepositedWall:
        data = dict(data)
        for side in ("right", "left"):
            data[side] = FaceRelief(**data[side])
        return cls(**data)

    def grid(self, length: float, height: float, spacing: float) -> tuple[tuple, tuple]:
        """The numbers and the sizes of the samples of a wall of about ``length`` and
        ``height``: the height the nearest whole number of periods of the ripple."""
        wave = self.period * self.layer
        height = max(1, round(height / wave)) * wave
        shape = tuple(max(2, round(s / spacing)) for s in (length, height))
        return shape, (length / shape[0], height / shape[1])

    def faces(self, length: float, height: float, spacing: float, *, seed=None):
        """The two faces of a wall, periodic along and up it: ``(right, left, spacing)``, their
        distances from the path ``(along, up)``, the right ones negative, as
        :meth:`~morphogen.analysis.wall_scans.StraightenedWall.faces` measures them, and the
        sizes of their samples (:meth:`grid`). ``seed``: an integer or a generator."""
        rng = np.random.default_rng(seed)
        shape, h = self.grid(float(length), float(height), float(spacing))
        c = float(self.correlation)
        first = self.right.field(shape, h, rng)
        second = self.left.field(shape, h, rng)
        if c != 0 and self.right.rms > 0 and self.left.rms > 0:
            second = math.sqrt(1.0 - c * c) * second + c * self.left.rms / self.right.rms * first
        z = (np.arange(shape[1]) + 0.5) * h[1]
        wave = np.cos(2.0 * math.pi * z / (self.period * self.layer))
        right = 0.5 * self.thickness + first + self.right.ripple * wave
        left = 0.5 * self.thickness + second + self.left.ripple * wave
        return -right, left, h

    def image(self, length: float, height: float, spacing: float, *, seed=None,
              margin: float | None = None):  # fmt: skip
        """The voxels of a wall (:class:`~morphogen.image.VoxelImage`): 1 its metal, 0 the air;
        its axes along the wall, up it and through it, the faces of the plates of morphoGen;
        ``margin``: the air left beyond the farthest points of the faces (two voxels by
        default)."""
        from morphogen.image import VoxelImage

        right, left, h = self.faces(length, height, spacing, seed=seed)
        spacing = float(spacing)
        margin = 2.0 * spacing if margin is None else float(margin)
        half = max(float(-right.min()), float(left.max())) + margin
        n = max(1, math.ceil(2.0 * half / spacing))
        y = (np.arange(n) + 0.5 - 0.5 * n) * spacing
        metal = (y > right[:, :, None]) & (y < left[:, :, None])
        return VoxelImage(metal.astype(np.uint8), (*h, spacing))

    @classmethod
    def measured(cls, right, left, spacing, *, layer: float, period: int = 2,
                 trend: float = 15.0) -> DepositedWall:  # fmt: skip
        """The wall identified from its measured faces.

        ``right`` and ``left``: their distances from the path, ``(along, up)``, NaN where they
        are not found; ``spacing``: their samples (mm); ``layer``: the height of the layers of
        the toolpath, near which the built one is sought (within 10 %); ``trend``: the parts of
        the relief longer than this (mm; the shape of the part, the drift of the bead) are taken
        out by a Gaussian of half that deviation."""
        h = tuple(float(s) for s in np.broadcast_to(np.asarray(spacing, dtype=float), (2,)))
        faces = [-np.asarray(right, dtype=float), np.asarray(left, dtype=float)]
        if faces[0].ndim != 2 or faces[0].shape != faces[1].shape:
            raise ValueError("DepositedWall.measured: two faces (along, up) of one shape")
        reliefs = [_relief(f, h, float(trend)) for f in faces]
        built = _wave(reliefs, h[1], float(layer) * period)
        z = (np.arange(faces[0].shape[1]) + 0.5) * h[1]
        out, randoms = [], []
        for relief in reliefs:
            ripple, wave = _ripple(relief, z, built)
            rest = relief - wave
            randoms.append(rest)
            out.append(FaceRelief(*_covariance_fit(rest, h), ripple=ripple))
        both = np.isfinite(randoms[0]) & np.isfinite(randoms[1])
        a, b = randoms[0][both], randoms[1][both]
        flat = len(a) < 2 or min(a.std(), b.std()) < 1e-12
        thickness = float(np.nanmean(faces[0] + faces[1]))
        return cls(thickness, built / period, out[0], out[1], period,
                   0.0 if flat else float(np.corrcoef(a, b)[0, 1]))  # fmt: skip


def _relief(face: np.ndarray, h, trend: float) -> np.ndarray:
    """A face without its slow part, and without the points five deviations away."""
    from morphogen.analysis.wall_scans import background

    ok = np.isfinite(face)
    if ok.mean() < 0.1:
        raise ValueError("DepositedWall.measured: a face found on less than a tenth of the wall")
    relief = np.where(ok, face - background(face, 0.5 * trend, h), np.nan)
    relief = np.where(np.abs(relief) <= 5.0 * np.nanstd(relief) + 1e-12, relief, np.nan)
    return relief - np.nanmean(relief)


def _profile(relief: np.ndarray) -> np.ndarray:
    """The mean of a relief along the wall, at each height (0 where nothing is seen)."""
    seen = np.isfinite(relief)
    return np.where(seen, relief, 0.0).sum(axis=0) / np.maximum(seen.sum(axis=0), 1)


def _wave(reliefs, step: float, wave: float) -> float:
    """The length of the ripple nearest to ``wave``: the largest amplitude of the mean profiles
    of the faces, each over its deviation, within 10 % of it."""
    trial = wave * np.linspace(0.9, 1.1, 401)
    power = np.zeros(len(trial))
    for relief in reliefs:
        q = _profile(relief)
        z = (np.arange(len(q)) + 0.5) * step
        window = np.hanning(len(q) + 2)[1:-1]
        q = q - np.average(q, weights=window)
        turn = np.exp(-2j * math.pi * z[None, :] / trial[:, None])
        power += np.abs(turn @ (q * window)) ** 2 / max(float(np.sum((q * window) ** 2)), 1e-30)
    return float(trial[np.argmax(power)])


def _ripple(relief: np.ndarray, z: np.ndarray, wave: float) -> tuple[float, np.ndarray]:
    """The amplitude of the ripple of length ``wave`` of a relief, straight along the wall, less
    what the random part puts there by chance (the mean power of its neighbours), and the
    ripple itself at each height."""
    q = _profile(relief)
    n = len(q)
    window = np.hanning(n + 2)[1:-1]
    q = q - np.average(q, weights=window)

    def at(f):
        return 2.0 * np.sum(q * window * np.exp(-2j * math.pi * f * z)) / window.sum()

    f0, df = 1.0 / wave, 1.0 / (n * (z[1] - z[0]))
    value = at(f0)
    beside = [abs(at(f0 + k * df)) ** 2 for k in (-6, -5, -4, 4, 5, 6) if f0 + k * df > df]
    chance = float(np.median(beside)) if beside else 0.0
    return (math.sqrt(max(abs(value) ** 2 - chance, 0.0)),
            (value * np.exp(2j * math.pi * f0 * z)).real)  # fmt: skip


def _covariance_fit(relief: np.ndarray, h) -> tuple[float, float, float, float]:
    """The deviation, the two lengths and the exponent of the random part of a relief: least
    squares on its covariance, over lags up to 6 mm along and 4 mm up (a quarter of the
    face at most), its points missing left out of the pairs."""
    from scipy.optimize import least_squares

    seen = np.isfinite(relief)
    deviation = float(np.nanstd(relief))
    if deviation < 1e-9:
        return 0.0, h[0], h[1], 1.0
    double = [2 * n for n in relief.shape]
    one = np.fft.rfft2(np.where(seen, relief, 0.0), double)
    two = np.fft.rfft2(seen.astype(float), double)
    pairs = np.fft.irfft2(np.abs(two) ** 2, double)
    c = np.fft.irfft2(np.abs(one) ** 2, double) / np.maximum(pairs, 1.0)
    most = [max(3, min(round(r / s), n // 4))
            for r, s, n in zip((6.0, 4.0), h, relief.shape, strict=True)]  # fmt: skip
    c = c[: most[0], : most[1]] / deviation**2
    x, z = np.meshgrid(*(s * np.arange(m) for s, m in zip(h, most, strict=True)), indexing="ij")

    def rest(q):
        r = np.hypot(x / np.exp(q[1]), z / np.exp(q[2]))
        return (q[0] ** 2 * np.exp(-(r ** q[3])) - c).ravel()

    low = [0.0, math.log(0.3 * h[0]), math.log(0.3 * h[1]), 0.3]
    high = [2.0, math.log(1e3), math.log(1e3), 2.0]
    best = min((least_squares(rest, [1.0, math.log(a), math.log(b), 1.2], bounds=(low, high))
                for a, b in ((1.0, 1.0), (8.0, 1.0))), key=lambda f: f.cost)  # fmt: skip
    q = best.x
    return float(q[0] * deviation), math.exp(q[1]), math.exp(q[2]), float(q[3])


def section_moduli(thickness, middle=None) -> dict[str, float]:
    """The thicknesses of the plates as stiff as a wall of variable thickness.

    ``thickness``: its map ``(along, up)``; ``middle``: that of its mid-surface, which adds the
    bending of a wall that wanders (free to bend: one more term, ``12 e² / t³``).

    Returns ``mean``, ``least`` (the first percentile of the thickness), and, along the wall and
    up it (``_along``, ``_up``), ``tension`` and ``bending``: the thickness of the even plate
    of the same stiffness, each line of the wall along the load a bar of variable section, the
    lines in parallel: ``t = mean_lines(1 / mean_line(1 / t + 12 e² / t³))`` in tension,
    ``t³ = mean_lines(1 / mean_line(1 / t³))`` in bending. The first is a lower bound of the
    stiffness in tension of a sheet in plane stress (its stress, along the lines, balances the
    load), near it for waves long against the thickness."""
    t = np.asarray(thickness, dtype=float)
    if t.ndim != 2 or not np.all(np.isfinite(t)) or not np.all(t > 0):
        raise ValueError("section_moduli: a map (along, up) of thicknesses above 0")
    e = np.zeros_like(t) if middle is None else np.asarray(middle, dtype=float)
    out = {"mean": float(t.mean()), "least": float(np.percentile(t, 1.0))}
    for axis, name in ((0, "along"), (1, "up")):
        off = e - e.mean(axis=axis, keepdims=True)
        bar = 1.0 / np.mean(1.0 / t + 12.0 * off**2 / t**3, axis=axis)
        out[f"tension_{name}"] = float(bar.mean())
        out[f"bending_{name}"] = float(np.mean(1.0 / np.mean(1.0 / t**3, axis=axis)) ** (1 / 3))
    return out


#: Walls of 316L identified on both halves of the arc of four coupons of Gonzalez-Val et al.
#: (2021) and averaged (the right face outside of the loop, the left one inside, found on 91 %
#: of the wall of 9 and 10, 66 % of 5 and 71 % of 11): 9 and 10, 850 W, 6 mm/s, layers of
#: 0.70 mm; 5 and 11, 650 W, 10 mm/s, 0.46 mm; voxels of 0.1 mm
COUPONS_316L = {
    5: DepositedWall(3.100, 0.478, FaceRelief(0.059, 1.4, 2.7, 0.42, 0.0023),
                     FaceRelief(0.289, 0.87, 1.18, 1.65, 0.0067), correlation=0.04),
    9: DepositedWall(2.648, 0.687, FaceRelief(0.065, 9.3, 1.06, 0.94, 0.0130),
                     FaceRelief(0.176, 1.03, 0.62, 1.87, 0.0196), correlation=-0.26),
    10: DepositedWall(2.684, 0.694, FaceRelief(0.063, 7.1, 1.46, 0.96, 0.0105),
                      FaceRelief(0.172, 0.88, 0.77, 1.86, 0.0112), correlation=-0.11),
    11: DepositedWall(3.096, 0.473, FaceRelief(0.064, 2.3, 8.3, 0.32, 0.0028),
                      FaceRelief(0.308, 0.79, 1.23, 1.45), correlation=0.06),
}  # fmt: skip
