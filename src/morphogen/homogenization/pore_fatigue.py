"""Fatigue from the pores of a material: the severity of each pore of a scan, the pore that
breaks the specimen, and the S–N curve of the porous material from that of the sound one.

A pore of a printed metal behaves in fatigue as a small crack of the same size. Murakami &
Endo (1994) measure it by ``√area``, the square root of the area of its projection on the
plane normal to the largest principal stress, whatever its shape: the largest stress
intensity factor along its front is

    K = Y σ √(π √area),        Y = 0.65 at the surface, 0.5 inside

(within 10 %, for cracks whose length is less than about five times their depth;
:func:`intensity`). The sizes are here in micrometres, the stresses in MPa and the
intensities in MPa√m.

**The fatigue limit** (an amplitude) with a pore of a given ``√area``:

* :class:`MurakamiLimit`: ``σ_w = C (HV + 120) / √area^(1/6) · ((1 - R) / 2)^α``, ``α =
  0.226 + HV 1e-4``, from the Vickers hardness ``HV`` (kgf/mm²) alone, with ``C = 1.43`` for
  a pore at the surface, 1.41 for one just below it and 1.56 inside, for ``√area`` below
  about 1000 µm. The threshold of the small crack that it states grows as ``√area^(1/3)``.
  It never exceeds the limit of the sound material, about ``1.6 HV``. Alloys whose sound
  limit is not ``1.6 HV`` (titanium) are given by that limit instead
  (:meth:`MurakamiLimit.from_plain`), as NIST does for AM Bench 2025: the hardness is then
  a parameter that stands for it;
* :class:`ElHaddadLimit`: ``σ_w = σ_0 / √(1 + √area / √area_0)`` (El Haddad et al. 1979, in
  ``√area``; Beretta & Romano 2017), between the limit ``σ_0`` of the sound material and
  the threshold ``ΔK_th`` of long cracks, ``√area_0 = (ΔK_th / (0.65 · 2 σ_0))² / π``.

**The pores** (:class:`Pores`): their ``√area``, where they stand (``"surface"``,
``"subsurface"``, ``"internal"``) and the stress at each over the largest of the specimen (the
gradient of a bending test). They come from a labelled image (:meth:`Pores.from_labels`:
the true projected areas), or from the centres and sizes that an analysis of the image
gives, in a round bar in tension or in rotating bending (:meth:`Pores.round_bar`). Each has
its severity: its stress intensity factor, or the stress over the fatigue limit that a law
gives it. The most severe is the one expected to break the specimen
(:attr:`Pores.critical`, :meth:`Pores.order`); its :meth:`Pores.equivalent` size is that of
the pore as severe at the surface, under the full stress.

A pore near the surface acts as a surface one. With ``near="ligament"`` (the default) it does
when the ligament that parts it from the surface is narrower than the pore, and its area is
then that of the pore and the ligament together (the procedure of Masuo et al. 2018 for the
defects of fracture surfaces). With ``near="ratio"`` it does when the radius ``a`` of the
disc of its area exceeds ``ratio`` times the depth ``h`` of its centre, its area unchanged;
the value 0.8 is one in use for which no source was read here: a parameter to vary. The two
rules rank the pores close to the surface differently: compare them when the critical pore
is small.

**The largest pore of a volume** (:class:`Largest`, :func:`fit_largest`): the maxima of
the sizes over blocks of equal volume follow Gumbel's law, ``F(x) = exp(-exp(-(x - λ) /
δ))``, fitted by maximum likelihood (Murakami 2002; ASTM E2283 for inclusions); the largest
over ``n`` blocks has the same law, ``λ`` moved by ``δ ln n``.

**The S–N curve of the porous material** (:class:`PorousCurve`). In a tension test, one
load, small pores leave the strength as it is; at the life ``N_e`` of the fatigue limit they
lower it by the factor ``f = σ_w(√area) / σ_w(sound)``. Between the two the reduction is
taken to grow linearly with the logarithm of the life,

    σ(N, √area) = min(σ_sound(N), σ_t) · f^w,    w = ln(N / N_s) / ln(N_e / N_s),

``N_s = 1`` the tension test, as the effect of a notch is interpolated between the static
strength and the fatigue limit in design handbooks; ``σ_t`` is the tensile strength, which
caps the sound curve at short lives. Nothing is fitted to the porous material. The
interpolation is an assumption, not a law of crack growth: the life that Paris' law gives
from ``√area``, without initiation, is far shorter than the tests of AM Bench 2025 (theory
notes §352, :func:`growth_life`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize

from morphogen.homogenization.sn_curves import SNCurve

#: Where a pore stands
LOCATIONS = ("surface", "subsurface", "internal")
#: The factor ``Y`` of the stress intensity factor ``Y σ √(π √area)`` (Murakami & Endo 1994)
SHAPES = {"surface": 0.65, "subsurface": 0.65, "internal": 0.5}
#: The constant ``C`` of Murakami's fatigue limit
CONSTANTS = {"surface": 1.43, "subsurface": 1.41, "internal": 1.56}
#: The limit of a sound material over its Vickers hardness (MPa per kgf/mm²)
SOUND = 1.6
#: The largest ``√area`` (µm) for which Murakami's law is stated
LARGEST_ROOT_AREA = 1000.0
#: The radius of a pore over the depth of its centre above which it acts as a surface one,
#: under the rule ``near="ratio"`` (see the module)
NEAR = 0.8


def _positive(name: str, **values) -> None:
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = math.nan
        if isinstance(value, bool) or not (math.isfinite(number) and number > 0):
            raise ValueError(f"{name}: a positive {key}, got {value!r}")


def _sizes(name: str, root_area) -> np.ndarray:
    sizes = np.asarray(root_area, dtype=float)
    if np.any(~(sizes > 0)):
        raise ValueError(f"{name}: positive root areas (µm)")
    return sizes


def _of(table: dict, location) -> np.ndarray:
    """The values of ``table`` at ``location``, a name or an array of names."""
    names = np.asarray(location, dtype=object)
    out = np.empty(names.shape)
    for index, name in np.ndenumerate(names):
        if name not in table:
            raise ValueError(f"location: one of {', '.join(LOCATIONS)}, got {name!r}")
        out[index] = table[name]
    return out


def _like(values, *models):
    values = np.asarray(values, dtype=float)
    return float(values) if all(np.ndim(m) == 0 for m in models) else values


def intensity(stress, root_area, location="surface"):
    """The largest stress intensity factor (MPa√m) along the front of a pore of ``root_area``
    (µm) under ``stress`` (MPa): ``Y σ √(π √area)`` (see the module)."""
    sizes = _sizes("intensity", root_area)
    shape = _of(SHAPES, location)
    values = shape * np.asarray(stress, dtype=float) * np.sqrt(np.pi * sizes * 1e-6)
    return _like(values, stress, root_area, location)


def growth_life(stress, root_area, coefficient, exponent, *, final=1000.0, location="surface"):
    """The number of cycles in which a pore of ``root_area`` (µm) taken for a crack grows to
    ``final`` (µm) under a range of ``stress`` (MPa) by Paris' law, ``da/dN = coefficient
    ΔK^exponent`` (m/cycle, MPa√m), from the first cycle and without a threshold: a lower
    bound of the life where a crack must first start. The crack keeps the shape of a half
    disc of radius ``a`` at the surface, ``√area = a √(π/2)``, and of a disc inside, ``√area
    = a √π``."""
    sizes = _sizes("growth_life", root_area) * 1e-6
    _positive("growth_life", coefficient=coefficient, exponent=exponent, final=final)
    if np.any(sizes >= 1e-6 * final):
        raise ValueError("growth_life: pores smaller than the final size")
    unit = _of(SHAPES, location) * np.asarray(stress, dtype=float) * math.sqrt(math.pi)
    half = {name: math.sqrt(math.pi / 2.0) for name in ("surface", "subsurface")}
    speed = coefficient * _of({**half, "internal": math.sqrt(math.pi)}, location)
    power = 1.0 - exponent / 2.0
    if abs(power) < 1e-12:
        lengths = np.log(1e-6 * final / sizes)
    else:
        lengths = ((1e-6 * final) ** power - sizes**power) / power
    return _like(lengths / (speed * unit**exponent), stress, root_area, location)


# -- the fatigue limit with a pore -------------------------------------------------------------


@dataclass(frozen=True)
class MurakamiLimit:
    """Murakami's fatigue limit with a pore (see the module): ``hardness`` the Vickers
    hardness (kgf/mm²), ``ratio`` the load ratio R, ``plain`` the limit (an amplitude, MPa) of
    the sound material, ``1.6 HV ((1 - R) / 2)^α`` by default."""

    hardness: float
    ratio: float = -1.0
    plain: float | None = None

    def __post_init__(self) -> None:
        _positive("MurakamiLimit", hardness=self.hardness)
        if not self.ratio < 1.0:
            raise ValueError(f"MurakamiLimit: a load ratio below 1, got {self.ratio!r}")
        if self.plain is None:
            object.__setattr__(self, "plain", SOUND * self.hardness * self._mean)
        _positive("MurakamiLimit", plain=self.plain)

    @classmethod
    def from_plain(cls, plain: float, ratio: float = -1.0) -> MurakamiLimit:
        """The law whose sound material has the limit ``plain`` (MPa): the hardness is the one
        of which it is ``1.6 HV ((1 - R) / 2)^α``."""
        _positive("MurakamiLimit.from_plain", plain=plain)

        def gap(hardness: float) -> float:
            return cls(hardness, ratio).plain - plain

        # above R = -1 the limit rises with the hardness up to 1e4 / ln(2 / (1 - R)), far
        # above that of any metal unless R is close to 1
        top = 1e4 if ratio <= -1.0 else min(1e4, 1e4 / math.log(2.0 / (1.0 - ratio)))
        if gap(top) < 0:
            raise ValueError(f"MurakamiLimit.from_plain: no hardness gives {plain} at R = {ratio}")
        return cls(float(optimize.brentq(gap, 1e-6, top, xtol=1e-10)), ratio)

    @property
    def _mean(self) -> float:
        return ((1.0 - self.ratio) / 2.0) ** (0.226 + self.hardness * 1e-4)

    def limit(self, root_area, location="surface"):
        """The fatigue limit (an amplitude, MPa) with a pore of ``root_area`` (µm), at most
        that of the sound material."""
        sizes = _sizes("MurakamiLimit.limit", root_area)
        raw = _of(CONSTANTS, location) * (self.hardness + 120.0) / sizes ** (1.0 / 6.0)
        return _like(np.minimum(raw * self._mean, self.plain), root_area, location)

    def threshold(self, root_area, location="surface"):
        """The range of the stress intensity factor (MPa√m) at the threshold of the pore as a
        crack: ``3.3e-3 (HV + 120) √area^(1/3)`` at the surface and ``2.77e-3`` inside at
        R = -1, as long as the pore lowers the limit."""
        return 2.0 * intensity(self.limit(root_area, location), root_area, location)

    def size(self, limit, location="surface"):
        """The ``√area`` (µm) of the pore that gives the fatigue ``limit`` (MPa); 0 for a limit
        at or above that of the sound material."""
        limits = np.asarray(limit, dtype=float)
        raw = (_of(CONSTANTS, location) * (self.hardness + 120.0) * self._mean / limits) ** 6
        return _like(np.where(limits >= self.plain, 0.0, raw), limit, location)


@dataclass(frozen=True)
class ElHaddadLimit:
    """The fatigue limit with a pore between that of the sound material, ``plain`` (an
    amplitude, MPa), and the ``threshold`` of long cracks (a range ΔK, MPa√m), after El Haddad
    et al. (1979) in ``√area`` (see the module)."""

    plain: float
    threshold_range: float

    def __post_init__(self) -> None:
        _positive("ElHaddadLimit", plain=self.plain, threshold_range=self.threshold_range)

    @property
    def length(self) -> float:
        """``√area_0`` (µm): the size of the surface pore that divides the limit by √2."""
        ratio = self.threshold_range / (2.0 * SHAPES["surface"] * self.plain)
        return 1e6 * ratio**2 / math.pi

    def limit(self, root_area, location="surface"):
        """The fatigue limit (an amplitude, MPa) with a pore of ``root_area`` (µm)."""
        sizes = _sizes("ElHaddadLimit.limit", root_area)
        surface = sizes * (_of(SHAPES, location) / SHAPES["surface"]) ** 2
        return _like(self.plain / np.sqrt(1.0 + surface / self.length), root_area, location)

    def threshold(self, root_area, location="surface"):
        """The range of the stress intensity factor (MPa√m) at the limit of the pore: that of
        long cracks for the large pores, less for the small ones."""
        return 2.0 * intensity(self.limit(root_area, location), root_area, location)

    def size(self, limit, location="surface"):
        """The ``√area`` (µm) of the pore that gives the fatigue ``limit`` (MPa); 0 for a limit
        at or above that of the sound material."""
        limits = np.asarray(limit, dtype=float)
        surface = self.length * np.maximum((self.plain / limits) ** 2 - 1.0, 0.0)
        return _like(surface * (SHAPES["surface"] / _of(SHAPES, location)) ** 2, limit, location)


# -- the pores ---------------------------------------------------------------------------------


def projected_root_areas(labels, spacing=1.0, axis: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The labels of an image (0 the solid) and the ``√area`` of the projection of each along
    ``axis``, the direction of the stress: the pixels of the plane that some voxel of the
    label covers. ``spacing``: that of the voxels, a number or one per axis."""
    image = np.asarray(labels)
    if image.ndim != 3:
        raise ValueError(f"projected_root_areas: an image of three axes, got {image.ndim}")
    steps = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    if np.any(~(steps > 0)):
        raise ValueError("projected_root_areas: positive spacings")
    axis = range(3)[axis]
    where = np.nonzero(image)
    others = [k for k in range(3) if k != axis]
    names, inverse = np.unique(image[where], return_inverse=True)
    pixel = where[others[0]].astype(np.int64) * image.shape[others[1]] + where[others[1]]
    plane = image.shape[others[0]] * image.shape[others[1]]
    seen = np.unique(inverse.astype(np.int64) * plane + pixel)
    counts = np.bincount(seen // plane, minlength=len(names))
    return names, np.sqrt(counts * steps[others[0]] * steps[others[1]])


def _near_surface(root_area, depth, near: str, ratio: float, ligament=None):
    """The sizes and the locations of pores whose centres are at ``depth`` below a surface,
    their edges at ``ligament`` (those of discs of the same areas by default)."""
    radius = root_area / math.sqrt(math.pi)
    names = np.full(root_area.shape, "internal", dtype=object)
    if near == "ratio":
        close = radius > ratio * depth
        names[close] = "subsurface"
        names[depth <= radius] = "surface"
        return root_area, names
    if near == "ligament":
        if ligament is None:
            ligament = np.maximum(depth - radius, 0.0)
        close = ligament < 2.0 * radius
        names[close] = "surface"
        joined = np.sqrt(root_area**2 + 2.0 * radius * ligament)
        return np.where(close, joined, root_area), names
    raise ValueError(f"near: 'ratio' or 'ligament', got {near!r}")


@dataclass(frozen=True)
class Pores:
    """Pores in a stressed specimen: their ``root_area`` (µm), their ``location`` (one name,
    or one per pore), the ``stress`` at each over the largest of the specimen (1 by default)
    and their ``labels`` (0, 1, 2... by default)."""

    root_area: np.ndarray
    location: np.ndarray | str = "internal"
    stress: np.ndarray | float = 1.0
    labels: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        sizes = np.atleast_1d(_sizes("Pores", self.root_area))
        if sizes.ndim != 1 or not len(sizes):
            raise ValueError("Pores: a list of root areas, one at least")
        names = np.broadcast_to(np.asarray(self.location, dtype=object), sizes.shape)
        _of(SHAPES, names)
        stress = np.broadcast_to(np.asarray(self.stress, dtype=float), sizes.shape)
        if np.any(~(np.isfinite(stress) & (stress >= 0))):
            raise ValueError("Pores: stresses of zero or more over the largest")
        labels = np.arange(len(sizes)) if self.labels is None else np.asarray(self.labels)
        if labels.shape != sizes.shape:
            raise ValueError("Pores: one label per pore")
        for name, value in zip(
            ("root_area", "location", "stress", "labels"),
            (sizes, names, stress, labels),
            strict=True,
        ):
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        return len(self.root_area)

    @classmethod
    def round_bar(
        cls,
        positions,
        root_area,
        radius,
        *,
        bending: bool = True,
        near="ligament",
        ratio: float = NEAR,
        ligament=None,
        section=None,
        labels=None,
    ) -> Pores:
        """The pores of a round bar along its axis z: their ``positions`` from the axis (n x 2,
        x and y, µm), their ``root_area`` on the section (µm) and the ``radius`` of the bar
        (µm), one or that of the section of each pore. ``bending``: in rotating bending the
        stress grows from the axis to the surface, 1 in a section of radius ``section`` (the
        smallest of the radii by default) and ``(section / radius)³`` in the others;
        otherwise the bar is in tension, ``(section / radius)²``. ``near``, ``ratio``: the
        rule of the pores close to the surface (see the module); ``ligament``: the shortest
        distance from each pore to the surface (µm) where it was measured, that of a disc of
        the same area by default."""
        sizes = np.atleast_1d(_sizes("Pores.round_bar", root_area))
        points = np.asarray(positions, dtype=float).reshape(-1, 2)
        if len(points) != len(sizes):
            raise ValueError("Pores.round_bar: one position (x, y) per pore")
        radii = np.broadcast_to(np.asarray(radius, dtype=float), sizes.shape)
        if np.any(~(radii > 0)):
            raise ValueError("Pores.round_bar: positive radii")
        smallest = float(radii.min()) if section is None else float(section)
        distance = np.hypot(points[:, 0], points[:, 1])
        if ligament is not None:
            ligament = np.maximum(np.broadcast_to(ligament, sizes.shape), 0.0).astype(float)
        depth = np.maximum(radii - distance, 0.0)
        sizes, names = _near_surface(sizes, depth, near, ratio, ligament)
        stress = (smallest / radii) ** (3 if bending else 2)
        if bending:
            stress = stress * np.minimum(distance / radii, 1.0)
        return cls(sizes, names, stress, labels)

    @classmethod
    def from_labels(
        cls,
        image,
        spacing=1.0,
        *,
        axis: int = 2,
        depth=None,
        stress=None,
        near="ligament",
        ratio: float = NEAR,
    ) -> Pores:
        """The pores of a labelled ``image`` (0 the solid) under a stress along ``axis``, with
        their true projected areas. ``spacing`` is in µm. ``depth``: an image of the distances
        to the surface of the specimen (µm), read at the voxel of each pore nearest to its
        centre (without it, every pore is internal); ``stress``: an image of the stress over
        its largest, read at the same voxel."""
        from scipy import ndimage

        image = np.asarray(image)
        names, sizes = projected_root_areas(image, spacing, axis)
        if not len(names):
            raise ValueError("Pores.from_labels: no pore in the image")
        centres = np.array(ndimage.center_of_mass(image > 0, image, names))
        index = tuple(np.clip(np.rint(centres).astype(int), 0, np.array(image.shape) - 1).T)
        location = "internal"
        if depth is not None:
            below = np.asarray(depth, dtype=float)[index]
            sizes, location = _near_surface(sizes, below, near, ratio)
        relative = 1.0 if stress is None else np.asarray(stress, dtype=float)[index]
        return cls(sizes, location, relative, names)

    def severity(self, law=None) -> np.ndarray:
        """The severity of each pore under a unit largest stress: its stress intensity factor
        (MPa√m per MPa), or, with a ``law`` (:class:`MurakamiLimit`, :class:`ElHaddadLimit`),
        its stress over the fatigue limit that the law gives it (per MPa)."""
        if law is None:
            return intensity(self.stress, self.root_area, self.location)
        return self.stress / law.limit(self.root_area, self.location)

    def order(self, law=None) -> np.ndarray:
        """The indices of the pores from the most to the least severe."""
        return np.argsort(-self.severity(law), kind="stable")

    def rank(self, label, law=None) -> int:
        """The rank (1 the most severe) of the pore ``label``."""
        found = np.flatnonzero(self.labels == label)
        if len(found) != 1:
            raise ValueError(f"Pores.rank: {len(found)} pores of label {label!r}")
        severity = self.severity(law)
        return int((severity > severity[found[0]]).sum()) + 1

    @property
    def critical(self) -> int:
        """The index of the pore of the largest stress intensity factor."""
        return int(np.argmax(self.severity()))

    def equivalent(self, law=None) -> np.ndarray:
        """The ``√area`` (µm) of the surface pore under the largest stress as severe as each
        pore, by its stress intensity factor or by a ``law`` (0 for a pore that does not lower
        the limit of the sound material)."""
        if law is None:
            return (
                self.root_area * (self.stress * _of(SHAPES, self.location) / SHAPES["surface"]) ** 2
            )
        with np.errstate(divide="ignore"):
            limits = law.limit(self.root_area, self.location) / self.stress
        return law.size(np.minimum(limits, law.plain))


# -- the largest pore of a volume --------------------------------------------------------------


@dataclass(frozen=True)
class Largest:
    """Gumbel's law of the largest pore of a block, ``exp(-exp(-(x - mode) / scale))``:
    ``mode`` its most likely size, ``scale`` its spread (µm)."""

    mode: float
    scale: float

    def __post_init__(self) -> None:
        _positive("Largest", scale=self.scale)

    def over(self, blocks: float) -> Largest:
        """The law of the largest pore over ``blocks`` blocks (a volume, not a whole number of
        them as well)."""
        _positive("Largest.over", blocks=blocks)
        return Largest(self.mode + self.scale * math.log(blocks), self.scale)

    def quantile(self, probability):
        """The size that the largest pore stays below with ``probability``."""
        p = np.asarray(probability, dtype=float)
        if np.any(~((p > 0) & (p < 1))):
            raise ValueError("Largest.quantile: probabilities between 0 and 1")
        return _like(self.mode - self.scale * np.log(-np.log(p)), probability)

    def probability(self, size):
        """The probability that the largest pore is smaller than ``size``."""
        x = np.asarray(size, dtype=float)
        return _like(np.exp(-np.exp(-(x - self.mode) / self.scale)), size)

    def returned(self, period: float) -> float:
        """The size exceeded once in ``period`` blocks on average."""
        if not period > 1:
            raise ValueError("Largest.returned: a period above 1")
        return self.quantile(1.0 - 1.0 / period)


def fit_largest(maxima) -> Largest:
    """Gumbel's law of the largest sizes of blocks of equal volume, by maximum likelihood:
    the scale solves ``δ = mean(x) - Σ x e^(-x/δ) / Σ e^(-x/δ)``, which has one root."""
    x = np.asarray(maxima, dtype=float).ravel()
    if len(x) < 2 or np.any(~np.isfinite(x)) or np.ptp(x) == 0:
        raise ValueError("fit_largest: two different finite maxima at least")
    shifted = x - x.min()

    def gap(scale: float) -> float:
        weights = np.exp(-shifted / scale)
        return scale - shifted.mean() + float(weights @ shifted / weights.sum())

    spread = float(np.ptp(x))
    scale = optimize.brentq(gap, 1e-6 * spread, 10.0 * spread, xtol=1e-12 * spread)
    mode = x.min() - scale * math.log(float(np.exp(-shifted / scale).mean()))
    return Largest(float(mode), float(scale))


# -- the S–N curve of the porous material ------------------------------------------------------


@dataclass(frozen=True)
class PorousCurve:
    """The S–N curve of a material with a pore from that of the sound material, ``sound``
    (amplitudes, MPa), and the ``law`` of its fatigue limit (see the module). ``tensile``: the
    tensile strength that caps the sound curve (none by default); ``cycles``: the life of the
    fatigue limits of the law; ``start``: the life at which the pore has no effect yet."""

    sound: SNCurve
    law: MurakamiLimit | ElHaddadLimit
    tensile: float | None = None
    cycles: float = 1e7
    start: float = 1.0

    def __post_init__(self) -> None:
        _positive("PorousCurve", cycles=self.cycles, start=self.start)
        if self.tensile is not None:
            _positive("PorousCurve", tensile=self.tensile)
        if not self.start < self.cycles:
            raise ValueError("PorousCurve: the pores act from start to cycles, start < cycles")

    def stress(self, cycles, root_area, location="surface"):
        """The amplitude (MPa) that lasts ``cycles`` with a pore of ``root_area`` (µm)."""
        n = np.asarray(cycles, dtype=float)
        weight = np.clip(np.log(n / self.start) / math.log(self.cycles / self.start), 0.0, 1.0)
        sound = np.asarray(self.sound.stress(n))
        if self.tensile is not None:
            sound = np.minimum(sound, self.tensile)
        factor = np.asarray(self.law.limit(root_area, location)) / self.law.plain
        return _like(sound * factor**weight, cycles, root_area, location)

    def life(self, stress, root_area, location="surface", *, longest: float = 1e12):
        """The number of cycles that ``stress`` (an amplitude, MPa) lasts with a pore of
        ``root_area`` (µm): infinite for a stress that lasts ``longest`` cycles."""
        s, sizes, names = np.broadcast_arrays(
            np.asarray(stress, dtype=float),
            np.asarray(root_area, dtype=float),
            np.asarray(location, dtype=object),
        )
        low = np.full(s.shape, math.log(self.start))
        high = np.full(s.shape, math.log(longest))
        endless = s <= self.stress(np.exp(high), sizes, names)
        for _ in range(60):
            middle = 0.5 * (low + high)
            lasts = self.stress(np.exp(middle), sizes, names) >= s
            low, high = np.where(lasts, middle, low), np.where(lasts, high, middle)
        lives = np.where(endless, math.inf, np.exp(0.5 * (low + high)))
        return _like(lives, stress, root_area, location)

    def quantile(self, cycles, root_areas, survival: float = 0.5):
        """The amplitude (MPa) that a share ``survival`` of specimens outlasts at ``cycles``,
        the critical pore of each a surface pore of one of ``root_areas`` (µm): the scatter is
        that of the pores alone."""
        if not 0 < survival < 1:
            raise ValueError("PorousCurve.quantile: a survival between 0 and 1")
        sizes = np.atleast_1d(np.asarray(root_areas, dtype=float))
        n = np.atleast_1d(np.asarray(cycles, dtype=float))
        strengths = self.stress(n[:, None], sizes[None, :])
        out = np.quantile(strengths, 1.0 - survival, axis=1)
        return float(out[0]) if np.ndim(cycles) == 0 else out
