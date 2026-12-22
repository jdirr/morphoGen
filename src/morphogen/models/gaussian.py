"""Excursion sets of stationary Gaussian random fields."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy
from scipy import fft as sfft

from morphogen import settings, theory
from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.affine import (
    ANISOTROPY,
    Anisotropy,
    anisotropy_from_config,
    invariant_theory,
)
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng, seed_from_description

#: Spectral cut-off: modes with ``|k| * correlation_length`` above this are dropped
#: (the Gaussian spectrum is then below exp(-18) of its maximum).
K_CUTOFF = 6.0
#: Margin (in correlation lengths) added around non-periodic domains.
MARGIN = 3.0


def _half_space_modes(n_max: np.ndarray, box: np.ndarray, kmax: float):
    """Integer wave vectors m (one of each pair ±m, m != 0) with |2 pi m / box| <= kmax."""
    axes = [np.arange(-n, n + 1) for n in n_max]
    mx, my, mz = np.meshgrid(*axes, indexing="ij")
    m = np.stack([mx.ravel(), my.ravel(), mz.ravel()], axis=1)
    half = (
        (m[:, 0] > 0)
        | ((m[:, 0] == 0) & (m[:, 1] > 0))
        | ((m[:, 0] == 0) & (m[:, 1] == 0) & (m[:, 2] > 0))
    )
    m = m[half]
    k = 2.0 * np.pi * m / box
    keep = np.einsum("ij,ij->i", k, k) <= kmax * kmax
    return m[keep], k[keep]


@register_kind
class GaussianField(Microstructure):
    """Phase 1 = {Y > threshold} for a unit-variance Gaussian field Y.

    Y is a finite sum of Fourier modes on the generation box (the domain if periodic,
    the domain enlarged by 3 correlation lengths otherwise), so the same realization
    can be evaluated exactly at any resolution.
    """

    kind = "gaussian_field"
    pointwise = True

    def __init__(
        self,
        domain,
        correlation_length,
        threshold,
        box_lower,
        box_lengths,
        mode_seed,
        anisotropy=None,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        #: The affine anisotropy of the covariance ``rho(|A^-1 h|)`` (None: isotropic)
        self.anisotropy = anisotropy
        self.correlation_length = float(correlation_length)
        self.threshold = float(threshold)
        self.box_lower = np.asarray(box_lower, dtype=float)
        self.box_lengths = np.asarray(box_lengths, dtype=float)
        self.mode_seed = mode_seed
        self._modes = None

    def modes(self):
        """Integer wave vectors and complex amplitudes C_m: Y(x) = Re sum C_m exp(i k_m.x)."""
        if self._modes is None:
            ell = self.correlation_length
            kmax = K_CUTOFF / ell
            if self.anisotropy is None:
                n_max = np.floor(kmax * self.box_lengths / (2.0 * np.pi)).astype(int)
                m, k = _half_space_modes(n_max, self.box_lengths, kmax)
            else:  # the spectrum of Y(A^-1 x) at k is that of Y at A^T k, |A^T k| >= s_min |k|
                reach = kmax / float(self.anisotropy.principal.min())
                n_max = np.floor(reach * self.box_lengths / (2.0 * np.pi)).astype(int)
                m, k = _half_space_modes(n_max, self.box_lengths, reach)
                k = k @ self.anisotropy.matrix
                keep = np.einsum("ij,ij->i", k, k) <= kmax * kmax
                m, k = m[keep], k[keep]
            spectrum = np.exp(-0.5 * ell * ell * np.einsum("ij,ij->i", k, k))
            var = spectrum / spectrum.sum()
            rng = np.random.default_rng(seed_from_description(self.mode_seed))
            a = rng.standard_normal(len(m))
            b = rng.standard_normal(len(m))
            # A cos + B sin = Re[(A - iB) e^{i k.x}]
            amplitudes = np.sqrt(var) * (a - 1j * b)
            self._modes = (m, amplitudes)
        return self._modes

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Values of the unit-variance Gaussian field at the voxel centres (float32)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        m, amp = self.modes()
        if len(m) == 0:
            raise ValueError("gaussian_excursion: correlation length too large for the box")
        x0 = grid.origin + 0.5 * grid.spacing - self.box_lower
        aligned = self.domain.periodic and np.all(np.array(grid.shape) > 2 * np.abs(m).max(axis=0))
        if aligned:
            data = self._field_fft(grid, m, amp, x0)
        else:
            data = self._field_separable(grid, m, amp, x0)
        return VoxelImage.from_grid(data, grid, name="field", metadata=self.image_metadata())

    def _field_fft(self, grid, m, amp, x0):
        # Y_j = Re sum_m C_m e^{i k_m.x0} e^{2 i pi m.j / n}: one inverse FFT on the grid
        k = 2.0 * np.pi * m / self.box_lengths
        coef = amp * np.exp(1j * (k @ x0))
        n = np.array(grid.shape)
        spec = np.zeros(tuple(n), dtype=np.complex128)
        idx = np.mod(m, n)
        np.add.at(spec, (idx[:, 0], idx[:, 1], idx[:, 2]), coef)
        y = sfft.ifftn(spec, workers=settings.workers()) * spec.size
        return np.ascontiguousarray(y.real, dtype=np.float32)

    def _field_separable(self, grid, m, amp, x0):
        # dense coefficient block, contracted axis by axis with exp(i k_a x_a), the axes of
        # fewest voxels first: a plane contracts its normal first, which keeps the blocks
        # to the size of the plane (x, y, z in turn for a cube)
        n_max = np.abs(m).max(axis=0)
        dense = np.zeros(tuple(2 * n_max + 1), dtype=np.complex128)
        dense[m[:, 0] + n_max[0], m[:, 1] + n_max[1], m[:, 2] + n_max[2]] = amp
        order = [int(a) for a in np.argsort(grid.shape, kind="stable")]
        out = np.transpose(dense, order)
        for axis in order:
            ma = np.arange(-n_max[axis], n_max[axis] + 1)
            xa = x0[axis] + np.arange(grid.shape[axis]) * grid.spacing[axis]
            e = np.exp(2j * np.pi * np.outer(ma, xa) / self.box_lengths[axis])
            out = np.tensordot(out, e, axes=([0], [0]))  # contracted axis moves to the end
        return np.ascontiguousarray(np.transpose(out.real, np.argsort(order)), dtype=np.float32)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            data = (self.field(grid=grid).data > self.threshold).astype(np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = (self.field(grid=fine).data > self.threshold).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def values_at(self, points) -> np.ndarray:
        """The Gaussian field ``Y`` at points of space (rows): the sum of its modes."""
        from morphogen.kernels.implicit import fourier_points

        m, amp = self.modes()
        if len(m) == 0:
            raise ValueError("gaussian_excursion: correlation length too large for the box")
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(pts))
        fourier_points(np.ascontiguousarray(m, dtype=np.int64), np.ascontiguousarray(amp.real),
                       np.ascontiguousarray(amp.imag), self.box_lengths, self.box_lower, pts,
                       out)  # fmt: skip
        return out

    def contains(self, points) -> np.ndarray:
        return self.values_at(points) > self.threshold

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """``(threshold - Y) * correlation_length`` at the points, as :meth:`level_set`."""
        return (self.threshold - self.values_at(points)) * self.correlation_length

    @property
    def lipschitz(self) -> float:
        """A bound of the slope of :meth:`level_set_at` (three times the root mean square
        of the gradient of ``Y``, times the correlation length)."""
        m, amp = self.modes()
        k = 2.0 * np.pi * m / self.box_lengths
        rms = np.sqrt(np.sum(np.abs(amp) ** 2 * np.einsum("ij,ij->i", k, k)))
        return float(3.0 * rms * self.correlation_length)

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """``(threshold - Y) * correlation_length``: negative in phase 1, roughly a distance
        near the interface."""
        f = self.field(shape, voxel_size=voxel_size, grid=grid)
        data = (self.threshold - f.data) * np.float32(self.correlation_length)
        return f.with_data(data.astype(np.float32), name="level_set")

    def summary(self) -> dict:
        return {"n_modes": len(self.modes()[0])}

    def _geometry(self) -> dict:
        out = {
            "correlation_length": self.correlation_length,
            "threshold": self.threshold,
            "box_lower": self.box_lower.tolist(),
            "box_lengths": self.box_lengths.tolist(),
            "mode_seed": self.mode_seed,
        }
        if self.anisotropy is not None:
            out["anisotropy"] = self.anisotropy.to_config()
        return out

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            geometry["correlation_length"],
            geometry["threshold"],
            geometry["box_lower"],
            geometry["box_lengths"],
            geometry["mode_seed"],
            anisotropy_from_config(geometry.get("anisotropy")),
            **kwargs,
        )


@register_kind
class GaussianPhases(Microstructure):
    """Three phases cut from Gaussian fields (Jeulin 2021, §4.4, §9.11.3): two levels
    ``a < b`` of one field ``Y`` (``rule="levels"``: phase 0 below ``a``, phase 1 between,
    phase 2 above ``b``), or the excursions of two independent fields (``rule="independent"``:
    phase 1 ``{Y_1 > z_1}``, phase 2 ``{Y_2 > z_2}`` outside it, phase 0 the rest). The fields
    are :class:`GaussianField` (their own ``threshold`` unused); the implicit function of
    each phase is a level of the fields times their correlation lengths."""

    kind = "gaussian_phases"
    pointwise = True  # the modes of its fields at any point

    def __init__(self, domain, fields, levels, *, rule: str = "levels", **kwargs):
        super().__init__(domain, **kwargs)
        self.fields = list(fields)
        self.levels = tuple(float(v) for v in levels)
        self.rule = str(rule)
        if self.rule not in ("levels", "independent"):
            raise ValueError(f"rule: levels or independent, got {rule!r}")
        if len(self.fields) != (1 if self.rule == "levels" else 2) or len(self.levels) != 2:
            raise ValueError("gaussian_phases: one field and two levels, or two fields")

    def implicit_phases(self) -> list[int]:
        return [0, 1, 2]

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The first Gaussian field at the voxel centres (float32)."""
        return self.fields[0].field(shape, voxel_size=voxel_size, grid=grid)

    def _functions(self, values) -> dict[int, np.ndarray]:
        """The implicit functions of the three phases from the values of the fields."""
        if self.rule == "levels":
            y, ell = values[0], self.fields[0].correlation_length
            a, b = self.levels
            return {0: (y - a) * ell, 1: np.maximum(a - y, y - b) * ell, 2: (b - y) * ell}
        (y1, y2), (z1, z2) = values, self.levels
        f1 = (z1 - y1) * self.fields[0].correlation_length
        f2 = (z2 - y2) * self.fields[1].correlation_length
        return {0: np.maximum(-f1, -f2), 1: f1, 2: np.maximum(f2, -f1)}

    def _labels(self, values) -> np.ndarray:
        if self.rule == "levels":
            y = values[0]
            return ((y > self.levels[0]).astype(np.uint8) + (y > self.levels[1])).astype(np.uint8)
        (y1, y2), (z1, z2) = values, self.levels
        out = np.where(y1 > z1, 1, np.where(y2 > z2, 2, 0))
        return out.astype(np.uint8)

    def _on(self, grid: Grid):
        return [f.field(grid=grid).data.astype(float) for f in self.fields]

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            return VoxelImage.from_grid(self._labels(self._on(grid)), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        inside = (self._labels(self._on(fine)) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = inside.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phases_at(self, points) -> np.ndarray:
        """The phase at points of space (rows)."""
        return self._labels([f.values_at(points) for f in self.fields])

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        phase = int(phase)
        if phase not in (0, 1, 2):
            raise ValueError(f"phase {phase}: the phases of this structure are [0, 1, 2]")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._functions(self._on(grid))[phase].astype(np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        return self._functions([f.values_at(points) for f in self.fields])

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    @property
    def lipschitz(self) -> float:
        return float(max(f.lipschitz for f in self.fields))

    def summary(self) -> dict:
        return {"n_modes": [len(f.modes()[0]) for f in self.fields]}

    def _geometry(self) -> dict:
        return {"rule": self.rule, "levels": list(self.levels),
                "fields": [f._geometry() for f in self.fields]}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        fields = [GaussianField._from_geometry(domain, g) for g in geometry["fields"]]
        return cls(domain, fields, geometry["levels"], rule=geometry["rule"], **kwargs)


@register
@dataclass(frozen=True)
class GaussianExcursion(Model):
    """Excursion set {Y > threshold} of a Gaussian field with covariance exp(-h^2 / 2 l^2).

    Give the volume fraction ``p`` of the excursion (threshold ``Phi^-1(1 - p)``) or the
    threshold itself. Periodic boxes should be at least ~10 correlation lengths wide. An
    ``anisotropy`` puts the metric of :mod:`morphogen.models.affine` in the covariance,
    ``rho(|A^-1 h|)``: correlation lengths ``s_i l`` along its principal axes, in periodic
    boxes too, whatever the axes (the modes of the box weighted by the spectrum at
    ``A^T k``).

    Three phases (Jeulin 2021, §4.4.2–4.4.4, §9.11.3): ``thresholds`` (or
    ``phase_fractions`` of phases 1 and 2) cut two levels ``a < b`` of the field (phase 0
    below ``a``, phase 1 between, phase 2 above ``b``), or, with ``fields: 2``, the
    excursions ``{Y_1 > z_1}`` (phase 1) and ``{Y_2 > z_2}`` outside it (phase 2) of two
    independent fields, the second of correlation length ``correlation_length_2``; the
    phases and their covariances are those of the bivariate normal law (:meth:`covariance`).
    """

    name = "gaussian_excursion"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "phase 0", 1: "excursion"}

    correlation_length: float = param(
        1.0, doc="Correlation length l of the Gaussian covariance", unit="length"
    )
    volume_fraction: float | None = param(
        None, doc="Volume fraction of the excursion", kind="fraction"
    )
    threshold: float | None = param(None, doc="Level of the excursion {Y > threshold}")
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)
    thresholds: tuple[float, ...] | None = param(
        None, kw_only=True, kind="floats",
        doc="Three phases: the two levels a < b of the field (phase 0 below a, 1 between, 2 "
        "above b), or with fields: 2 the levels z1, z2 of the two fields",
    )  # fmt: skip
    phase_fractions: tuple[float, ...] | None = param(
        None, kw_only=True, kind="floats",
        doc="Three phases: the volume fractions of phases 1 and 2 instead of the thresholds "
        "(phase 0 the rest)",
    )  # fmt: skip
    fields: int = param(
        1, kw_only=True, doc="Three phases: 1, two levels of one field; 2, the excursions of two "
        "independent fields, the first's phase 1 and the second's outside it phase 2",
    )  # fmt: skip
    correlation_length_2: float | None = param(
        None, kw_only=True, unit="length",
        doc="The correlation length of the second field (fields: 2; default "
        "correlation_length)",
    )  # fmt: skip

    def _validate(self) -> None:
        check_positive(self.correlation_length, "correlation_length")
        given = {
            "volume_fraction": self.volume_fraction,
            "threshold": self.threshold,
            "thresholds": self.thresholds,
            "phase_fractions": self.phase_fractions,
        }
        if sum(v is not None for v in given.values()) != 1:
            raise ValueError("give exactly one of " + ", ".join(given))
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.fields not in (1, 2):
            raise ValueError(f"fields: 1 or 2, got {self.fields!r}")
        if self.fields == 2 and self.thresholds is None and self.phase_fractions is None:
            raise ValueError("fields: 2 takes thresholds or phase_fractions (three phases)")
        if self.correlation_length_2 is not None:
            check_positive(self.correlation_length_2, "correlation_length_2")
        if self.thresholds is not None:
            if len(self.thresholds) != 2:
                raise ValueError("thresholds: two levels")
            if self.fields == 1 and not self.thresholds[0] < self.thresholds[1]:
                raise ValueError("thresholds: a < b (the lower level first)")
        if self.phase_fractions is not None:
            f = [float(v) for v in self.phase_fractions]
            if len(f) != 2 or min(f) <= 0.0 or sum(f) >= 1.0:
                raise ValueError("phase_fractions: the fractions of phases 1 and 2, positive, "
                                 "their sum below 1")  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        if not self.three_phases:
            return dict(self.phases)
        if self.fields == 1:
            return {0: "below", 1: "between", 2: "above"}
        return {0: "neither", 1: "first excursion", 2: "second excursion"}

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return not self.three_phases

    @property
    def three_phases(self) -> bool:
        """Whether the model cuts three phases (``thresholds`` or ``phase_fractions``)."""
        return self.thresholds is not None or self.phase_fractions is not None

    @property
    def levels(self) -> tuple[float, float]:
        """The two levels of three phases: ``(a, b)`` of one field, ``(z_1, z_2)`` of two."""
        if self.thresholds is not None:
            return float(self.thresholds[0]), float(self.thresholds[1])
        p1, p2 = (float(v) for v in self.phase_fractions)
        if self.fields == 1:  # P(Y > b) = p2, P(a < Y <= b) = p1
            return float(scipy.stats.norm.isf(p1 + p2)), float(scipy.stats.norm.isf(p2))
        # P(Y_1 > z_1) = p1, P(Y_2 > z_2) (1 - p1) = p2
        return float(scipy.stats.norm.isf(p1)), float(scipy.stats.norm.isf(p2 / (1.0 - p1)))

    @property
    def level(self) -> float:
        if self.threshold is not None:
            return self.threshold
        if self.three_phases:
            return self.levels[1] if self.fields == 1 else self.levels[0]
        return float(scipy.stats.norm.isf(self.volume_fraction))

    def generate(self, domain: Domain, seed: SeedLike = None) -> GaussianField:
        rng, seed_info = make_rng(seed)
        ell = self.correlation_length
        a = None if self.anisotropy is None or self.anisotropy.is_identity else self.anisotropy
        reach = ell if a is None else ell * float(a.principal.max())
        if domain.periodic:
            lower, lengths = domain.lower, domain.lengths
        else:
            lower = domain.lower - MARGIN * reach
            lengths = domain.lengths + 2.0 * MARGIN * reach
        # the modes are drawn from a child seed so that they can be regenerated lazily
        mode_seed = {"entropy": int(rng.integers(0, 2**63)), "spawn_key": []}
        if not self.three_phases:
            return GaussianField(
                domain, ell, self.level, lower, lengths, mode_seed, a, model=self, seed=seed_info
            )
        first = GaussianField(domain, ell, self.levels[0], lower, lengths, mode_seed, a)
        if self.fields == 1:
            return GaussianPhases(domain, [first], self.levels, rule="levels", model=self,
                                  seed=seed_info)  # fmt: skip
        ell2 = self.correlation_length_2 or ell
        reach2 = ell2 if a is None else ell2 * float(a.principal.max())
        if domain.periodic:
            lower2, lengths2 = domain.lower, domain.lengths
        else:
            lower2 = domain.lower - MARGIN * reach2
            lengths2 = domain.lengths + 2.0 * MARGIN * reach2
        seed2 = {"entropy": int(rng.integers(0, 2**63)), "spawn_key": []}
        second = GaussianField(domain, ell2, self.levels[1], lower2, lengths2, seed2, a)
        return GaussianPhases(domain, [first, second], self.levels, rule="independent",
                              model=self, seed=seed_info)  # fmt: skip

    def _surface(self, level: float, ell: float) -> float:
        """The specific surface of the level ``level`` of a field of correlation length
        ``ell``: ``(2/pi) sqrt(lambda_2) exp(-level^2/2)``, ``lambda_2 = 1/ell^2``."""
        return 2.0 / math.pi / ell * math.exp(-0.5 * level * level)

    def _three_phase_theory(self) -> dict[str, float]:
        """Fractions and specific surfaces of the three phases (Jeulin 2021, (4.29)-(4.31),
        (4.36)-(4.37) p. 125 and 129; §9.11.3 p. 296-297)."""
        z1, z2 = self.levels
        ell = self.correlation_length
        if self.fields == 1:
            cdf = scipy.stats.norm.cdf
            f = (float(cdf(z1)), float(cdf(z2) - cdf(z1)), float(scipy.stats.norm.sf(z2)))
            s1, s2 = self._surface(z1, ell), self._surface(z2, ell)
            surfaces = (s1, s1 + s2, s2)
        else:
            ell2 = self.correlation_length_2 or ell
            q1, q2 = float(scipy.stats.norm.cdf(z1)), float(scipy.stats.norm.cdf(z2))
            f = (q1 * q2, 1.0 - q1, q1 * (1.0 - q2))
            s1, s2 = self._surface(z1, ell), self._surface(z2, ell2)
            # the boundary of A and B^c: that of A outside B, and that of B inside A
            surfaces = (s1 * q2 + s2 * q1, s1, s1 * (1.0 - q2) + s2 * q1)
        out = {"threshold_1": z1, "threshold_2": z2}
        for k in range(3):
            out[f"phase_fraction_{k}"] = f[k]
            out[f"specific_surface_{k}"] = surfaces[k]
        out["volume_fraction"] = f[1]
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        if self.three_phases:
            return self._three_phase_theory()
        lam = self.level
        p = float(scipy.stats.norm.sf(lam))
        # second spectral moment -rho''(0) of the covariance: 1 / l^2
        lam2 = 1.0 / self.correlation_length**2
        g = math.exp(-0.5 * lam**2)
        out = {
            "threshold": lam,
            "volume_fraction": p,
            "specific_surface": 2.0 / math.pi * math.sqrt(lam2) * g,
            # Adler's Gaussian kinematic formulae: 2 pi times the Euler density of the
            # plane sections, and the Euler density of the excursion
            "mean_curvature_density": lam2 / math.sqrt(2.0 * math.pi) * lam * g,
            "euler_density": lam2**1.5 / (4.0 * math.pi**2) * (lam**2 - 1.0) * g,
            "integral_range": self.integral_range(),
            "variance_exponent": 1.0,
        }
        if self.anisotropy is not None and not self.anisotropy.is_identity:
            out = invariant_theory(out)
        return out

    def covariance(self, h, i: int | None = None, j: int | None = None) -> np.ndarray:
        """C(h) = P(Y(x) > l, Y(x + h) > l) with rho(h) = exp(-h^2 / 2 l^2). Three phases:
        ``C_ij(h) = P(x in phase i, x + h in phase j)`` (``i = j = 1`` by default), the
        boxes of the bivariate normal law for the levels of one field (§9.11.3, p. 297),
        the products of the two fields' for two independent fields ((4.29)-(4.34),
        p. 125-126; (4.36), p. 129)."""
        h = np.asarray(h, dtype=float)
        rho = np.exp(-0.5 * (h / self.correlation_length) ** 2)
        if not self.three_phases:
            return theory.bivariate_normal_upper(self.level, rho)
        i = 1 if i is None else int(i)
        j = i if j is None else int(j)
        if i not in (0, 1, 2) or j not in (0, 1, 2):
            raise ValueError("phases: 0, 1 or 2")
        z1, z2 = self.levels
        inf = np.inf
        if self.fields == 1:
            bands = {0: (-inf, z1), 1: (z1, z2), 2: (z2, inf)}
            (a1, b1), (a2, b2) = bands[i], bands[j]
            return theory.bivariate_normal_box(a1, b1, a2, b2, rho)
        ell2 = self.correlation_length_2 or self.correlation_length
        rho2 = np.exp(-0.5 * (h / ell2) ** 2)
        # the events of each field for each phase: (in, out or any) of its excursion
        first = {0: (-inf, z1), 1: (z1, inf), 2: (-inf, z1)}
        second = {0: (-inf, z2), 1: (-inf, inf), 2: (z2, inf)}
        (a1, b1), (a2, b2) = first[i], first[j]
        (c1, d1), (c2, d2) = second[i], second[j]
        return (theory.bivariate_normal_box(a1, b1, a2, b2, rho)
                * theory.bivariate_normal_box(c1, d1, c2, d2, rho2))  # fmt: skip

    def integral_range(self) -> float:
        if self.three_phases:  # of phase 1
            p = self._three_phase_theory()["phase_fraction_1"]
        else:
            p = float(scipy.stats.norm.sf(self.level))

        def f(h):
            return float(self.covariance(h)) - p * p

        return theory.radial_integral(f, 8.0 * self.correlation_length) / (p * (1.0 - p))
