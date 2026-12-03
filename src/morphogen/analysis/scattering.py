"""Small-angle scattering of images: the intensity that a two-phase medium scatters, its
invariant and Porod law, the T parameter of the mineral particles of bone, and the
patterns of a detector.

A two-phase medium (the indicator ``chi`` of a phase, of volume fraction ``phi``, and the
contrast ``drho`` of scattering length density with the rest) scatters, per unit volume,
the intensity::

    I(q) = drho^2 / V |int_V (chi(x) - phi) exp(-i q.x) dx|^2,

the Fourier transform of its covariance less ``phi^2`` (Debye, Anderson and Brumberger
1957). On a periodic image of ``N`` voxels of volume ``v``, at the wavevectors
``q = 2 pi k / L`` of the box, ``I(q) = drho^2 v / N |FFT(chi - phi)|^2``. Its integral
over reciprocal space is the invariant ``Q = int I d^3q / (2 pi)^3 = drho^2 phi (1 - phi)``,
exact on the voxels (Parseval), and ``J = int_0^inf q^2 I(q) dq = 2 pi^2 Q`` for the
spherical average. At large ``q`` an interface of area ``S`` per unit volume gives
Porod's law ``I(q) ~ P / q^4``, ``P = 2 pi drho^2 S`` (Porod 1951), below the size of the
voxels, whose staircase scatters too.

The T parameter of Fratzl et al. (1991, 1996), ``T = 4 J / (pi P) = 4 phi (1 - phi) / S``,
is a mean thickness of the phases: the thickness of plates at ``phi = 1/2``, the mineral
particles of bone in its collagen (Fratzl 2003, Fratzl and Weinkamer 2007). It does not
depend on ``phi`` for the randomly coloured cells of a tessellation, needles at small
``phi`` that merge into plates (Fratzl 1994): ``T = 2 / S_cells``, ``S_cells`` the
surface of the cell walls per unit volume.

:func:`scattering` returns the spherical average of the intensity and these quantities;
:meth:`Scattering.pattern` the image of a detector normal to a beam along an axis (the
intensity at the wavevectors normal to the beam: small angles), and
:meth:`Scattering.azimuthal` its azimuthal profile, from which the orientation of
anisotropic particles is read (Fratzl 2003), such as the tilt of the cellulose fibrils of
wood (Lichtenegger et al. 1999). An image that is not periodic is multiplied by a Hann
window first, its edges otherwise scattering as interfaces; its invariant is then that of
the windowed image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft

from morphogen import settings
from morphogen.analysis.basic import as_array, indicator
from morphogen.analysis.surface import specific_surface
from morphogen.image import VoxelImage

#: The default Porod range, as fractions of the Nyquist wavenumber ``pi / h``.
PORODS = (0.12, 0.3)


@dataclass
class Scattering:
    """The scattering of an image (lengths in its units, wavenumbers in their inverse).

    ``q``, ``intensity``, ``counts``: the spherical average of the intensity per unit
    volume in shells of ``q``, and the number of wavevectors in each; ``volume_fraction``
    and ``invariant`` (``Q = contrast^2 phi (1 - phi)``, exact on a periodic image);
    ``specific_surface``: the interface of the image per unit volume (Crofton);
    ``porod_range``: the range of ``q`` over which the Porod constant is the mean of
    ``q^4 I(q)``."""

    q: np.ndarray
    intensity: np.ndarray
    counts: np.ndarray
    volume_fraction: float
    invariant: float
    contrast: float
    specific_surface: float
    porod_range: tuple[float, float]
    spectrum: np.ndarray | None = None
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    shape: tuple[int, int, int] = (1, 1, 1)

    @property
    def porod_constant(self) -> float:
        """``P``: the mean of ``q^4 I(q)`` over the Porod range."""
        lo, hi = self.porod_range
        keep = (self.q >= lo) & (self.q <= hi) & (self.counts > 0)
        if not keep.any():
            raise ValueError(f"porod_range: no wavenumber between {lo:g} and {hi:g}")
        w = self.counts[keep]
        return float(np.sum(w * self.q[keep] ** 4 * self.intensity[keep]) / np.sum(w))

    @property
    def porod_surface(self) -> float:
        """The specific surface of Porod's law, ``P / (2 pi contrast^2)``."""
        return self.porod_constant / (2.0 * math.pi * self.contrast**2)

    @property
    def T(self) -> float:
        """Fratzl's T parameter from the curve: ``4 J / (pi P)``, ``J = 2 pi^2 Q``."""
        return 8.0 * math.pi * self.invariant / self.porod_constant

    @property
    def T_surface(self) -> float:
        """The T parameter from the measures of the image: ``4 phi (1 - phi) / S``."""
        phi = self.volume_fraction
        return 4.0 * phi * (1.0 - phi) / self.specific_surface if self.specific_surface else 0.0

    def integral(self) -> float:
        """``J``: the integral of ``q^2 I(q)`` over the shells (``2 pi^2 Q`` when the
        shells reach the Nyquist wavenumber; less for an image too coarse)."""
        dq = np.diff(np.concatenate([[0.0], 0.5 * (self.q[1:] + self.q[:-1]), [self.q[-1]]]))
        return float(np.sum(self.q**2 * self.intensity * dq))

    def _require_spectrum(self) -> np.ndarray:
        if self.spectrum is None:
            raise ValueError("scattering(..., keep=True): the spectrum was not kept")
        return self.spectrum

    def pattern(self, axis: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The detector of a beam along ``axis``: the intensity at the wavevectors normal
        to it (a 2-D array centred on ``q = 0``, the axes of the image in their order),
        and the wavenumbers of its two axes."""
        full = self._full_spectrum()
        n = full.shape
        plane = np.take(full, 0, axis=axis)
        plane = np.fft.fftshift(plane)
        other = [a for a in range(3) if a != axis]
        qs = [np.fft.fftshift(2 * math.pi * np.fft.fftfreq(n[a], d=self.spacing[a])) for a in other]
        return plane, qs[0], qs[1]

    def azimuthal(
        self, axis: int = 2, q_range: tuple[float, float] | None = None, bins: int = 36
    ) -> tuple[np.ndarray, np.ndarray]:
        """The azimuthal profile of the detector of a beam along ``axis``: the mean
        intensity in sectors of the angle (degrees, from the first axis of the detector,
        modulo 180: the pattern is centrosymmetric), over ``q_range`` (by default the
        middle of the shells)."""
        plane, qa, qb = self.pattern(axis)
        a, b = np.meshgrid(qa, qb, indexing="ij")
        q = np.hypot(a, b)
        if q_range is None:
            q_range = (float(self.q[0]) * 4.0, float(self.q[-1]) * 0.25)
        keep = (q >= q_range[0]) & (q <= q_range[1])
        angle = np.degrees(np.arctan2(b, a)) % 180.0
        edges = np.linspace(0.0, 180.0, bins + 1)
        idx = np.clip(np.digitize(angle[keep], edges) - 1, 0, bins - 1)
        total = np.bincount(idx, weights=plane[keep], minlength=bins)
        count = np.bincount(idx, minlength=bins)
        centres = 0.5 * (edges[1:] + edges[:-1])
        return centres, np.where(count > 0, total / np.maximum(count, 1), 0.0)

    def _full_spectrum(self) -> np.ndarray:
        """The intensity at every wavevector of the box (from the half that was kept)."""
        half = self._require_spectrum()
        nx, ny, nz = self.shape
        full = np.empty((nx, ny, nz), dtype=half.dtype)
        kz = half.shape[2]
        full[:, :, :kz] = half
        if nz > kz:  # the conjugate half: I(-q) = I(q)
            rest = np.arange(kz, nz)
            ix, iy = (-np.arange(nx)) % nx, (-np.arange(ny)) % ny
            full[:, :, kz:] = half[ix][:, iy][:, :, (-rest) % nz]
        return full

    def to_dict(self) -> dict:
        return {
            "q": self.q.tolist(),
            "intensity": self.intensity.tolist(),
            "volume_fraction": self.volume_fraction,
            "invariant": self.invariant,
            "porod_constant": self.porod_constant,
            "specific_surface": self.specific_surface,
            "porod_surface": self.porod_surface,
            "T": self.T,
            "T_surface": self.T_surface,
        }


def _hann(shape) -> np.ndarray:
    out = np.ones(shape, dtype=np.float64)
    for a, n in enumerate(shape):
        if n > 1:
            w = np.hanning(n + 2)[1:-1]
            out *= w.reshape([n if b == a else 1 for b in range(3)])
    return out


def scattering(
    image,
    phase: int = 1,
    *,
    contrast: float = 1.0,
    bins: int | None = None,
    porod: tuple[float, float] | None = None,
    periodic: bool | None = None,
    keep: bool = False,
) -> Scattering:
    """The small-angle scattering of ``phase`` of an image (see the module).

    ``contrast``: the difference of scattering length density between the phase and the
    rest (the intensity scales as its square); ``bins``: the number of shells of ``q``,
    from ``2 pi / L`` to the Nyquist wavenumber ``pi / h`` (by default half the largest
    side of the image in voxels); ``porod``: the range of ``q`` of the Porod constant (by
    default 0.12 to 0.3 times ``pi / h``: features of ten voxels and more, away from the
    voxels); ``keep``: keep the spectrum for the detector patterns."""
    data = as_array(image)
    if data.dtype.kind == "f":
        raise ValueError("scattering needs a phase image (not partial volumes)")
    spacing = tuple(float(s) for s in (image.spacing if isinstance(image, VoxelImage)
                                        else (1.0, 1.0, 1.0)))  # fmt: skip
    if periodic is None:
        periodic = image.periodic if isinstance(image, VoxelImage) else True
    chi = indicator(data, phase).astype(np.float64)
    if chi.ndim == 2:
        chi = chi[:, :, None]
    shape = chi.shape
    phi = float(chi.mean())
    field = chi - phi
    if not periodic:
        w = _hann(shape)
        field = field * w / math.sqrt(float(np.mean(w**2)))
    voxel = float(np.prod(spacing))
    n = int(np.prod(shape))
    spectrum = sfft.rfftn(field, workers=settings.workers())
    power = (np.abs(spectrum) ** 2) * (contrast**2 * voxel / n)
    del spectrum
    # the wavevectors of the half spectrum, and the weight of each (its conjugate twin)
    qx = 2 * math.pi * np.fft.fftfreq(shape[0], d=spacing[0])
    qy = 2 * math.pi * np.fft.fftfreq(shape[1], d=spacing[1])
    qz = 2 * math.pi * np.fft.rfftfreq(shape[2], d=spacing[2])
    weight = np.full(len(qz), 2.0)
    weight[0] = 1.0
    if shape[2] % 2 == 0:
        weight[-1] = 1.0
    qq = np.sqrt(qx[:, None, None] ** 2 + qy[None, :, None] ** 2 + qz[None, None, :] ** 2)
    ww = np.broadcast_to(weight[None, None, :], power.shape)
    box = np.asarray(shape) * np.asarray(spacing)
    q_min = 2 * math.pi / float(box[np.asarray(shape) > 1].max())
    q_max = math.pi / float(min(s for s, m in zip(spacing, shape, strict=True) if m > 1))
    nbins = int(bins) if bins else max(8, max(shape) // 2)
    edges = np.linspace(0.5 * q_min, q_max, nbins + 1)
    flat_q, flat_p, flat_w = qq.ravel(), power.ravel(), ww.ravel()
    inside = (flat_q > 0) & (flat_q <= q_max)
    idx = np.clip(np.digitize(flat_q[inside], edges) - 1, 0, nbins - 1)
    counts = np.bincount(idx, weights=flat_w[inside], minlength=nbins)
    total = np.bincount(idx, weights=(flat_p * flat_w)[inside], minlength=nbins)
    sum_q = np.bincount(idx, weights=(flat_q * flat_w)[inside], minlength=nbins)
    ok = counts > 0
    q = np.where(ok, sum_q / np.maximum(counts, 1e-300), 0.5 * (edges[1:] + edges[:-1]))
    intensity = np.where(ok, total / np.maximum(counts, 1e-300), 0.0)
    invariant = float(np.sum(power * ww)) / float(np.prod(box))
    if porod is None:
        porod = (PORODS[0] * q_max, PORODS[1] * q_max)
    surface = (
        specific_surface(image, phase, periodic=periodic)
        if isinstance(image, VoxelImage) else
        specific_surface(VoxelImage(data.astype(np.uint8), spacing=spacing, periodic=periodic),
                         phase)
    )  # fmt: skip
    return Scattering(
        q=q[ok],
        intensity=intensity[ok],
        counts=counts[ok],
        volume_fraction=phi,
        invariant=invariant,
        contrast=float(contrast),
        specific_surface=float(surface),
        porod_range=(float(porod[0]), float(porod[1])),
        spectrum=power if keep else None,
        spacing=spacing,
        shape=tuple(int(s) for s in shape),
    )
