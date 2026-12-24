"""Grains deposited at random in a thick slice, and their image in transmission (Jeulin 2021,
§15.6, p. 537-539: TEM micrographs of boehmite nanoparticles).

Electrons crossing the slice along ``z`` are absorbed by the grains: the logarithm of the
transmitted intensity at ``x`` is ``Z(x) = μ ∫ 1_A(x, z) dz``. Counting each grain on its own,
``Z(x) = Σ_k Z'_k(x - x_k)``, ``Z'_k = μ t_k`` the chord of the grain ``k`` along ``z``
(15.15): a dilution random function of the plane, of the intensity ``θ_A = θ e`` (germs per
unit area: ``θ`` per unit volume in a slice of thickness ``e``). Its moments (15.16)-(15.17):

* the mean ``θ_A μ E[V]`` (the volume of a grain is the integral of its chords);
* the centred covariance ``C(h) = θ_A μ^2 g(h)``, ``g(h) = E ∫ t(x) t(x + h) dx`` the mean
  transitive covariogram of the chords: for aligned boxes ``e^2 (L - |h_x|)^+ (l - |h_y|)^+``,
  for spheres a radial quadrature (``g(0) = 2π R^4``), for turned boxes the numerical method of
  §15.6.3, the chords of drawn grains on a fine grid and the autocorrelation of their images.

The grains are parallelepipeds of edges ``L, l, e`` (the book's boehmite particles), aligned,
lying flat turned about ``z`` (``planar``), turned at random (``isotropic``) or not uniformly
(``fisher``: the edge ``e`` follows a Fisher law of concentration ``κ`` about ``z``, from
isotropic at ``κ = 0`` to lying flat as ``κ`` grows), or spheres; their centres are Poisson
points of the slice, the domain's thickness along ``z``.

A mixture of kinds of grains (§15.6.3: the two sizes of nanoparticles of boehmite, Fig.
15.3) is the sum of the dilution random functions of each kind, independent: its mean and
centred covariance are the sums of theirs, ``C(h) = μ^2 Σ_i θ_A,i g_i(h)``, the transitive
covariograms averaged over the frequencies of the kinds (15.16)-(15.17); :class:`SliceMixture`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial.transform import Rotation

from morphogen._utils import check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.combination import Combined
from morphogen.models.polyhedra import PolyhedronUnion
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng

#: Shapes of the grains.
GRAINS = ("box", "sphere")
#: Orientations of the boxes.
ORIENTATIONS = ("aligned", "planar", "isotropic", "fisher")


def box_chords(x, y, centre, frame, half) -> np.ndarray:
    """The chords along ``z`` of a box (centre, rotation ``frame`` whose columns are its axes,
    half edges ``half``) at the points ``(x, y)``: the intersection of its three slabs with the
    vertical lines."""
    lo = np.full(np.shape(x), -np.inf)
    hi = np.full(np.shape(x), np.inf)
    px, py = x - centre[0], y - centre[1]
    for i in range(3):
        a = frame[:, i]
        base = a[0] * px + a[1] * py  # a . (p - c) at z = c_z
        if abs(a[2]) < 1e-12:
            inside = np.abs(base) <= half[i]
            lo = np.where(inside, lo, np.inf)
            continue
        z1 = (-half[i] - base) / a[2]
        z2 = (half[i] - base) / a[2]
        lo = np.maximum(lo, np.minimum(z1, z2))
        hi = np.minimum(hi, np.maximum(z1, z2))
    return np.maximum(hi - lo, 0.0)


def fisher_frames(rng, n: int, kappa: float) -> np.ndarray:
    """``n`` frames whose third axis follows the Fisher law of concentration ``κ`` about
    ``z`` (density ``∝ exp(κ cos θ)``; uniform at ``κ = 0``), turned uniformly about it."""
    u = rng.random(n)
    if kappa > 0.0:
        cos_t = 1.0 + np.log(u + (1.0 - u) * math.exp(-2.0 * kappa)) / kappa
    else:
        cos_t = 2.0 * u - 1.0
    cos_t = np.clip(cos_t, -1.0, 1.0)
    sin_t = np.sqrt(1.0 - cos_t**2)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    psi = rng.uniform(0.0, 2.0 * math.pi, n)
    e3 = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=1)
    a = np.stack([np.cos(phi) * cos_t, np.sin(phi) * cos_t, -sin_t], axis=1)  # ⟂ e3
    b = np.cross(e3, a)
    e1 = np.cos(psi)[:, None] * a + np.sin(psi)[:, None] * b
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=2)


@register
@dataclass(frozen=True)
class ThickSlice(Model):
    """Grains deposited at random in a thick slice (Jeulin 2021, §15.6): boxes of edges ``L, l,
    e`` (aligned, lying flat turned about ``z``, or turned at random) or spheres on Poisson
    points of the slice; their image in transmission along ``z``, ``Z = μ Σ_k t_k``, is a
    dilution random function of their chords, with its mean and covariance in closed form."""

    name = "thick_slice"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "grains"}
    count_label = "grains"

    intensity: float = param(0.05, doc="Grains per unit volume of the slice", unit="1/volume")
    grain: str = param("box", doc="box or sphere", kind="str")
    length: Distribution = param(3.0, doc="Edge L of the boxes", kind="distribution",
                                 unit="length")  # fmt: skip
    width: Distribution = param(1.5, doc="Edge l of the boxes", kind="distribution",
                                unit="length")  # fmt: skip
    thickness: Distribution = param(0.6, doc="Edge e of the boxes", kind="distribution",
                                    unit="length")  # fmt: skip
    radius: Distribution = param(1.0, doc="Radius of the spheres", kind="distribution",
                                 unit="length")  # fmt: skip
    orientation: str = param("planar", doc="Boxes: aligned, planar (turned about z), "
                             "isotropic or fisher", kind="str")  # fmt: skip
    concentration: float = param(5.0, doc="fisher: concentration κ of the edge e about z "
                                 "(0: isotropic)")  # fmt: skip
    absorption: float = param(
        1.0, doc="Absorption μ of the grains per unit length", unit="1/length"
    )

    def _validate(self) -> None:
        check_positive(self.intensity, "intensity")
        check_positive(self.absorption, "absorption")
        if self.grain not in GRAINS:
            raise ValueError(f"grain: one of {', '.join(GRAINS)}, got {self.grain!r}")
        if self.orientation not in ORIENTATIONS:
            raise ValueError(f"orientation: one of {', '.join(ORIENTATIONS)}, "
                             f"got {self.orientation!r}")  # fmt: skip
        check_positive(self.concentration, "concentration", allow_zero=True)

    # -- the grains ---------------------------------------------------------------------------

    def _frames(self, rng, n: int) -> np.ndarray:
        if self.orientation == "aligned" or self.grain == "sphere":
            return np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        if self.orientation == "planar":
            return Rotation.from_euler("z", rng.uniform(0.0, 2.0 * math.pi, (n, 1))).as_matrix()
        if self.orientation == "fisher":
            return fisher_frames(rng, n, self.concentration)
        return Rotation.random(n, random_state=rng).as_matrix()

    def _halves(self, rng, n: int) -> np.ndarray:
        return 0.5 * np.stack([self.length.sample(rng, n), self.width.sample(rng, n),
                               self.thickness.sample(rng, n)], axis=1)  # fmt: skip

    def _extent(self) -> float:
        if self.grain == "sphere":
            return float(self.radius.upper())
        return 0.5 * math.sqrt(float(self.length.upper()) ** 2 + float(self.width.upper()) ** 2
                               + float(self.thickness.upper()) ** 2)  # fmt: skip

    def mean_volume(self) -> float:
        """``E[V]`` of a grain."""
        if self.grain == "sphere":
            return 4.0 / 3.0 * math.pi * self.radius.moment(3)
        return float(self.length.mean() * self.width.mean() * self.thickness.mean())

    # -- the image and its moments ----------------------------------------------------------

    def area_intensity(self, domain: Domain) -> float:
        """``θ_A = θ e``: the grains per unit area of the image, ``e`` the slice."""
        return self.intensity * float(domain.size[2])

    def mean(self, domain: Domain) -> float:
        """``E Z = θ_A μ E[V]`` (15.8 with the chords, whose integral is the volume)."""
        return self.area_intensity(domain) * self.absorption * self.mean_volume()

    def transitive_covariogram(self, h, *, samples: int = 400, resolution: float | None = None,
                               seed: int = 0) -> np.ndarray:  # fmt: skip
        """``g(h) = E ∫ t(x) t(x + h) dx`` along ``x`` (15.17): closed for aligned boxes, a radial
        quadrature for spheres, otherwise the numerical method of §15.6.3: the chords of
        ``samples`` drawn grains on a grid of spacing ``resolution``, the autocorrelation of
        each image by Fourier transforms, averaged (over the directions of ``h`` in the plane
        for turned grains)."""
        h = np.abs(np.asarray(h, dtype=float))
        if self.grain == "sphere":
            r, w = self.radius.quadrature(32)
            r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float) / np.sum(w)
            out = np.zeros(h.shape)
            for ri, wi in zip(r, w, strict=True):  # ∫ t(ρ) t(ρ + h) over the disc of radius ri
                x, wx = np.polynomial.legendre.leggauss(64)
                u = ri * x  # the abscissa along h, then across
                for ui, wu in zip(u, ri * wx, strict=True):
                    span = math.sqrt(max(ri * ri - ui * ui, 0.0))
                    v = span * x
                    t1 = 2.0 * np.sqrt(np.maximum(ri * ri - ui * ui - v * v, 0.0))
                    t2 = 2.0 * np.sqrt(np.maximum(ri * ri - (ui + h[..., None]) ** 2 - v * v, 0.0))
                    out += wi * wu * np.sum(span * wx * t1 * t2, axis=-1)
            return out
        if self.orientation == "aligned":
            ln, lw, lt = (np.asarray(d.quadrature(16)[0], dtype=float) for d in (self.length,
                          self.width, self.thickness))  # fmt: skip
            wn, ww, wt = (np.asarray(d.quadrature(16)[1], dtype=float) for d in (self.length,
                          self.width, self.thickness))  # fmt: skip
            wn, ww, wt = wn / wn.sum(), ww / ww.sum(), wt / wt.sum()
            e2 = float(np.sum(wt * lt * lt))
            along = np.sum(wn * np.maximum(ln - h[..., None], 0.0), axis=-1)
            return e2 * along * float(np.sum(ww * lw))
        rng = np.random.default_rng(seed)
        extent = 2.0 * self._extent()
        step = float(resolution) if resolution else extent / 128.0
        n = math.ceil(2.0 * extent / step)
        grid = (np.arange(n) - n / 2 + 0.5) * step
        x, y = np.meshgrid(grid, grid, indexing="ij")
        frames, halves = self._frames(rng, samples), self._halves(rng, samples)
        acc = np.zeros((n, n))
        for f, hf in zip(frames, halves, strict=True):
            t = box_chords(x, y, np.zeros(3), f, hf)
            spec = np.fft.rfft2(t)
            acc += np.fft.irfft2(spec * np.conj(spec), s=(n, n))
        acc *= step * step / samples
        lag = np.arange(n // 2) * step
        along = 0.5 * (acc[: n // 2, 0] + acc[0, : n // 2])  # the two axes of the grid
        return np.interp(h, lag, along)

    def covariance(self, h, domain: Domain) -> np.ndarray:
        """``C(h) = θ_A μ^2 g(h)``, the centred covariance of the image (15.16)."""
        return self.area_intensity(domain) * self.absorption**2 * self.transitive_covariogram(h)

    # -- realizations -------------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None):
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        extent = self._extent()
        if domain.periodic:
            if 2.0 * extent >= min(domain.size[:2]):
                raise ValueError(f"{self.name}: grains (extent {extent:g}) must be smaller "
                                 "than half the periodic box")  # fmt: skip
            lower, lengths = domain.lower, domain.lengths
        else:  # the germs of the slice, the window dilated across it
            lower = domain.lower - np.array([extent, extent, 0.0])
            lengths = domain.lengths + np.array([2.0 * extent, 2.0 * extent, 0.0])
        n = int(rng.poisson(self.intensity * float(np.prod(lengths))))
        centres = lower + rng.random((n, 3)) * lengths
        if self.grain == "sphere":
            balls = Spheres(centres, self.radius.sample(rng, n))
            return PrimitiveUnion(domain, spheres=balls, model=self, seed=seed_info)
        frames, halves = self._frames(rng, n), self._halves(rng, n)
        normals, offsets = [], []
        for c, f, hf in zip(centres, frames, halves, strict=True):
            for i in range(3):
                for sign in (1.0, -1.0):
                    normals.append(sign * f[:, i])
                    offsets.append(sign * f[:, i] @ c + hf[i])
        radii = np.linalg.norm(halves, axis=1)
        return PolyhedronUnion(domain, np.reshape(normals, (-1, 3)), np.asarray(offsets),
                               np.full(n, 6), centres, radii, model=self,
                               seed=seed_info)  # fmt: skip

    def projection(self, structure, shape) -> np.ndarray:
        """The image ``Z(x) = μ Σ_k t_k(x)`` of a realization on a grid ``shape = (nx, ny)`` of
        the face ``z`` of its domain (the chords of every grain, overlaps counted twice, as the
        dilution model has them; the images of the grains through the periodic faces
        included)."""
        domain = structure.domain
        nx, ny = int(shape[0]), int(shape[1])
        hx, hy = domain.size[0] / nx, domain.size[1] / ny
        x0 = domain.lower[0] + (np.arange(nx) + 0.5) * hx
        y0 = domain.lower[1] + (np.arange(ny) + 0.5) * hy
        x, y = np.meshgrid(x0, y0, indexing="ij")
        out = np.zeros((nx, ny))
        shifts = [(0.0, 0.0)]
        if domain.periodic:
            shifts = [(a * domain.size[0], b * domain.size[1]) for a in (-1, 0, 1)
                      for b in (-1, 0, 1)]  # fmt: skip
        if isinstance(structure, PrimitiveUnion):
            for c, r in zip(structure.spheres.centers, structure.spheres.radii, strict=True):
                for sx, sy in shifts:
                    d2 = (x - c[0] - sx) ** 2 + (y - c[1] - sy) ** 2
                    out += 2.0 * np.sqrt(np.maximum(r * r - d2, 0.0))
            return self.absorption * out
        for g in range(len(structure)):
            n, d = structure._faces(g)
            for sx, sy in shifts:
                # vertical lines through the shifted grain: n . (x, y, z) <= d
                px, py = x - sx, y - sy
                lo = np.full(x.shape, -np.inf)
                hi = np.full(x.shape, np.inf)
                for nf, df in zip(n, d, strict=True):
                    rest = df - nf[0] * px - nf[1] * py
                    if abs(nf[2]) < 1e-12:
                        lo = np.where(rest >= 0.0, lo, np.inf)
                    elif nf[2] > 0:
                        hi = np.minimum(hi, rest / nf[2])
                    else:
                        lo = np.maximum(lo, rest / nf[2])
                out += np.maximum(hi - lo, 0.0)
        return self.absorption * out

    def expected_count(self, domain: Domain) -> float:
        return self.intensity * domain.volume

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"mean_grain_volume": self.mean_volume()}
        if domain is not None:
            out["mean_image"] = self.mean(domain)
            out["image_variance"] = float(self.covariance(0.0, domain))
        return out


def _default_kinds() -> tuple:
    """The two kinds of the default mixture, as configurations (a default that the interface
    can show; the model turns them into :class:`ThickSlice` models)."""
    return (
        {"type": "thick_slice", "intensity": 0.03, "length": 3.0, "width": 1.5,
         "thickness": 0.6, "orientation": "planar"},
        {"type": "thick_slice", "intensity": 0.1, "length": 1.2, "width": 0.8,
         "thickness": 0.4, "orientation": "fisher", "concentration": 3.0},
    )  # fmt: skip


@register
@dataclass(frozen=True)
class SliceMixture(Model):
    """Grains of several kinds deposited at random in a thick slice (Jeulin 2021, §15.6.3:
    the two sizes of boehmite nanoparticles of Fig. 15.3, not uniformly oriented): each kind
    a :class:`ThickSlice`, independent; the image in transmission is the sum of their dilution
    random functions, its mean and covariance the sums of theirs."""

    name = "slice_mixture"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "grains"}
    count_label = "grains"

    kinds: tuple = param(_default_kinds(), doc="The kinds of grains: thick_slice models",
                         kind="models")  # fmt: skip

    def _validate(self) -> None:
        if not self.kinds:
            raise ValueError("kinds: at least one thick_slice model")
        for k in self.kinds:
            if not isinstance(k, ThickSlice):
                raise ValueError(f"kinds: thick_slice models, got {type(k).__name__}")

    def mean(self, domain: Domain) -> float:
        """The mean of the image, the sum of those of the kinds."""
        return float(sum(k.mean(domain) for k in self.kinds))

    def covariance(self, h, domain: Domain) -> np.ndarray:
        """The centred covariance of the image, ``Σ_i θ_A,i μ_i^2 g_i(h)`` (15.16)-(15.17)."""
        return sum(np.asarray(k.covariance(h, domain), dtype=float) for k in self.kinds)

    def generate(self, domain: Domain, seed: SeedLike = None):
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        parts = [k.generate(domain, seed=int(rng.integers(0, 2**62))) for k in self.kinds]
        return Combined(domain, "union", parts, model=self, seed=seed_info)

    def projection(self, structure, shape) -> np.ndarray:
        """The image of a realization, the sum of the images of its kinds."""
        return sum(k.projection(part, shape)
                   for k, part in zip(self.kinds, structure.parts, strict=True))  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return float(sum(k.expected_count(domain) for k in self.kinds))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        theta = sum(k.intensity for k in self.kinds)
        out = {"intensity": float(theta),
               "mean_grain_volume": float(sum(k.intensity * k.mean_volume() for k in self.kinds)
                                          / theta)}  # fmt: skip
        if domain is not None:
            out["mean_image"] = self.mean(domain)
            out["image_variance"] = float(self.covariance(0.0, domain))
        return out
