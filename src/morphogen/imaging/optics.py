"""The optics and the recording of synthetic images: point spread functions, grey levels,
noise and bit depth.

**Point spread.** The image of a point source is a Gaussian of standard deviations
``sigma = (s_x, s_y, s_z)`` (lengths of the structure; :class:`PointSpread`). The image of
an object is the object convolved with it, then averaged over each voxel. A microscope
gives the widths of its Gaussian from those of the diffraction pattern it approximates,
matched at half maximum (``sigma = FWHM / (2 sqrt(2 ln 2))``):

* across the optical axis (z), the Airy pattern ``[2 J1(v) / v]^2``, ``v = 2 π NA r / λ``,
  falls to half its maximum at ``v = 1.6163``: ``FWHM = 0.5145 λ / NA``;
* along it, the paraxial intensity of a widefield microscope ``[sin(u / 4) / (u / 4)]^2``,
  ``u = 2 π NA^2 z / (n λ)``, at ``u = 5.5662``: ``FWHM = 1.7718 n λ / NA^2``;
* a confocal microscope with an ideal pinhole multiplies the patterns of excitation and
  emission: the Gaussians of the two wavelengths multiply, ``1 / s^2 = 1 / s_ex^2 + 1 /
  s_em^2`` along each axis.

An X-ray tomograph gives its blur directly (a fraction of a voxel to a few voxels).

**Recording** (:class:`Acquisition`). The intensity, a fraction of the full scale ``2^b -
1`` of ``b`` bits, is recorded with an optional shot noise (Poisson counts of ``photons``
per full scale), plus a white Gaussian noise of standard deviation ``k (2^b - 1)`` (Tong et
al. 2026, Eq. 3: ``k`` is a fraction of the full scale), rounded to integers and clipped
to ``[0, 2^b - 1]``. :func:`add_noise` adds that noise to an image already recorded, as
Tong et al. make the second image of a static pair: the reference converted to 8 bits,
then noise, clipping and rounding.

Tong, Z. et al. (2026). Digital volume correlation challenge 2.0: an open, multimodal
benchmark dataset. *Exp. Mech.* doi:10.1007/s11340-026-01385-0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen._utils import as_triplet
from morphogen.image import VoxelImage

#: The full width at half maximum of the Airy pattern, in ``λ / NA``
FWHM_LATERAL = 0.5144970
#: The full width at half maximum of the paraxial axial intensity of a widefield
#: microscope, in ``n λ / NA^2``
FWHM_AXIAL = 1.7717859
#: ``sigma = FWHM_TO_SIGMA * FWHM`` for a Gaussian
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


@dataclass(frozen=True)
class PointSpread:
    """A Gaussian point spread function: its standard deviations along x, y and z, in the
    lengths of the structure (the optical axis of a microscope along z)."""

    sigma: tuple[float, float, float]

    def __post_init__(self) -> None:
        sigma = as_triplet(self.sigma, "sigma")
        if any(s < 0.0 for s in sigma):
            raise ValueError("sigma: the standard deviations are not negative")
        object.__setattr__(self, "sigma", sigma)

    @classmethod
    def from_fwhm(cls, fwhm) -> PointSpread:
        """The Gaussian of full widths at half maximum ``fwhm`` (one, or three)."""
        return cls(tuple(FWHM_TO_SIGMA * float(f) for f in as_triplet(fwhm, "fwhm")))

    @classmethod
    def widefield(cls, wavelength: float, na: float, refractive_index: float = 1.0):
        """The Gaussian of a widefield microscope: the Airy pattern across the axis, the
        paraxial intensity along it, matched at half maximum."""
        lateral, axial = _widths(wavelength, na, refractive_index)
        return cls.from_fwhm((lateral, lateral, axial))

    @classmethod
    def confocal(
        cls, excitation: float, emission: float, na: float, refractive_index: float = 1.0
    ) -> PointSpread:
        """The Gaussian of a confocal microscope of ideal pinhole: the product of the
        widefield patterns of the excitation and emission wavelengths."""
        ex = np.asarray(cls.widefield(excitation, na, refractive_index).sigma)
        em = np.asarray(cls.widefield(emission, na, refractive_index).sigma)
        return cls(tuple(float(v) for v in ex * em / np.sqrt(ex**2 + em**2)))

    @property
    def fwhm(self) -> tuple[float, float, float]:
        """The full widths at half maximum."""
        return tuple(s / FWHM_TO_SIGMA for s in self.sigma)

    def in_voxels(self, spacing) -> np.ndarray:
        """The standard deviations in voxels of ``spacing``."""
        return np.asarray(self.sigma, dtype=float) / np.asarray(as_triplet(spacing, "spacing"))

    def to_dict(self) -> dict:
        return {"sigma": list(self.sigma)}


def _widths(wavelength: float, na: float, n: float) -> tuple[float, float]:
    wavelength, na, n = float(wavelength), float(na), float(n)
    if wavelength <= 0.0:
        raise ValueError("wavelength: a positive length")
    if not 0.0 < na < n:
        raise ValueError("na: the numerical aperture lies between 0 and the refractive index")
    return FWHM_LATERAL * wavelength / na, FWHM_AXIAL * n * wavelength / na**2


@dataclass(frozen=True)
class Acquisition:
    """How a detector records intensities (fractions of its full scale): ``bits`` per
    voxel (8 or 16), a white Gaussian noise of standard deviation ``noise`` times the full
    scale (``k`` of Tong et al. 2026, Eq. 3), and an optional shot noise of ``photons``
    counts per full scale."""

    bits: int = 8
    noise: float = 0.0
    photons: float | None = None

    def __post_init__(self) -> None:
        if int(self.bits) not in (8, 16):
            raise ValueError("bits: 8 or 16")
        object.__setattr__(self, "bits", int(self.bits))
        if not self.noise >= 0.0:
            raise ValueError("noise: a fraction of the full scale, not negative")
        if self.photons is not None and not self.photons > 0.0:
            raise ValueError("photons: a positive number of counts per full scale")

    @property
    def full_scale(self) -> int:
        """The largest grey level, ``2^b - 1``."""
        return (1 << self.bits) - 1

    @property
    def dtype(self):
        return np.uint8 if self.bits == 8 else np.uint16

    @property
    def noise_sd(self) -> float:
        """The standard deviation of the Gaussian noise in grey levels, ``k (2^b - 1)``."""
        return float(self.noise) * self.full_scale

    def record(self, intensity, seed=None) -> np.ndarray:
        """Grey levels of intensities (fractions of the full scale): shot noise, Gaussian
        noise, rounding and clipping."""
        rng = np.random.default_rng(seed)
        values = np.asarray(intensity, dtype=np.float64)
        if self.photons is not None:
            values = rng.poisson(np.clip(values, 0.0, None) * self.photons) / self.photons
        values = values * self.full_scale
        if self.noise > 0.0:
            values = values + rng.normal(0.0, self.noise_sd, values.shape)
        return np.clip(np.rint(values), 0, self.full_scale).astype(self.dtype)

    def to_dict(self) -> dict:
        return {"bits": self.bits, "noise": float(self.noise), "photons": self.photons}


def add_noise(
    image, noise: float, *, bits: int | None = None, rescale: bool = False, seed=None
) -> VoxelImage:
    """An image recorded again with a white Gaussian noise of standard deviation ``noise``
    times the full scale (Tong et al. 2026, Eq. 3): the image converted to ``bits`` (its
    own depth by default; 8 bits for an image of floats, taken as fractions of the full
    scale), the noise added, clipped and rounded. ``rescale``: the levels stretched from
    their minimum to their maximum over the full scale first (a 16-bit image that uses a
    small part of its range, converted to 8 bits)."""
    img = image if isinstance(image, VoxelImage) else VoxelImage(np.asarray(image))
    data = np.asarray(img.data)
    if bits is None:
        bits = 16 if data.dtype == np.uint16 else 8
    acq = Acquisition(bits=bits, noise=noise)
    if rescale:
        lo, hi = float(data.min()), float(data.max())
        fraction = (data.astype(np.float64) - lo) / (hi - lo if hi > lo else 1.0)
    elif data.dtype.kind == "f":
        fraction = data.astype(np.float64)
    else:
        own = np.iinfo(data.dtype).max if data.dtype.kind in "ui" else 1
        fraction = data.astype(np.float64) / float(own)
    out = acq.record(fraction, seed)
    return VoxelImage(
        out,
        spacing=img.spacing,
        origin=img.origin,
        periodic=img.periodic,
        name="grey",
        metadata=dict(img.metadata),
    )
