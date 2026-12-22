"""Mosaic random functions (Jeulin 2021, ch. 8): the cells of Poisson planes, each given an
independent random value, and the sums of independent Poisson mosaics.

**The mosaic function.** Each cell of a random tessellation takes a value drawn
independently from a law ``G`` (Definition 8.1, p. 257): ``Z(x)`` is the value of the cell
of ``x``. With ``r(h)`` the probability that ``x`` and ``x + h`` lie in one cell and ``s(h_1,
h_2)`` that ``x``, ``x + h_1`` and ``x + h_2`` do (§8.4, p. 261–264):

* ``P(Z(x) < z) = G(z)`` (§8.4.2);
* ``P(Z(x) ≥ z_1, Z(x + h) ≥ z_2) = r(h) T(z_1 ∨ z_2) + (1 - r(h)) T(z_1) T(z_2)``, ``T = 1 -
  G`` (8.11), and ``P(Z(x) < z_1, Z(x + h) < z_2) = r(h) G(z_1 ∧ z_2) + (1 - r(h)) G(z_1)
  G(z_2)`` (8.12);
* the central covariance ``W_2(h) = D^2[Z] r(h)`` (8.14) and third-order correlation
  ``W_3(h_1, h_2) = s(h_1, h_2) E[(Z - E Z)^3]`` (8.19): only the points in one cell count.

**The Poisson mosaic** (§8.5): the cells of Poisson planes of surface density ``γ``, met
by a segment of direction ``v`` at the rate ``λ(v) = γ E|u . v|`` (``γ / 2`` for isotropic
normals in space; ``γ w_a`` along the axis ``a`` for planes normal to the axes with the
shares ``w_a``). Two points share a cell when no plane separates them, three when no plane
cuts the triangle they make: ``r(h) = exp(-λ |h|)`` and ``s(h_1, h_2) = exp(-λ (|h_1| + |h_2|
+ |h_2 - h_1|) / 2)`` isotropic ((8.22), with the book's ``λ_3``: ``λ = π λ_3``), the number
of planes per unit length along each axis times the span of the points along it for planes
normal to the axes. Along a segment of length ``l`` the planes are Poisson: the supremum and
the infimum of the function over it have the laws ``P(Z^∨(l) < z) = G(z) exp(-λ l (1 -
G(z)))`` and ``P(Z^∧(l) ≥ z) = T(z) exp(-λ l G(z))`` (8.28)–(8.29).

**Sums of Poisson mosaics** ((8.26)–(8.27), p. 266): ``Z = Σ_i Z_i``, independent Poisson
mosaics of densities ``γ_i`` and laws ``G_i``, are not mosaics of the intersections of their
cells, but ``W_2(h) = Σ_i D^2[Z_i] r_i(h)`` and ``W_3(h_1, h_2) = Σ_i E[(Z_i - E Z_i)^3]
s_i(h_1, h_2)``; the law of ``Z`` is the convolution of the ``G_i`` (here from 10^6 draws).

The phases are the levels of the function: phase ``k`` between the ``k``-th threshold and
the next. The value of a cell comes from its 64-bit key (that of the cell of Poisson planes,
:mod:`morphogen.models.poisson_mosaic`) mixed with a salt of the realization: the same cell,
the same value, on any grid and at any point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy.optimize import brentq

from morphogen._jit import njit, prange
from morphogen._utils import check_fraction
from morphogen.distributions import Distribution, distribution_from_config
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import hyperplanes as _kernels
from morphogen.kernels.hyperplanes import splitmix64
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.poisson_mosaic import Hyperplanes
from morphogen.seeding import SeedLike, make_rng

#: Entries of the table of the quantiles of a law of values (sorted draws).
_TABLE = 1 << 16
_S11 = np.uint64(11)
_UNIT = 1.0 / 9007199254740992.0  # 2^-53


@njit(parallel=True, cache=True)
def _uniforms(keys, salt, out):
    """A uniform of ``[0, 1)`` per cell key, mixed with the salt of a term."""
    for p in prange(keys.shape[0]):
        out[p] = float(splitmix64(keys[p] ^ salt) >> _S11) * _UNIT


@lru_cache(maxsize=64)
def _table(config: str, salt: int) -> np.ndarray:
    """The quantiles of a law (``_TABLE`` sorted draws, the same for the same salt)."""
    import json

    law = distribution_from_config(json.loads(config), "values")
    rng = np.random.default_rng(int(salt) % (2**63))
    return np.sort(np.asarray(law.sample(rng, _TABLE), dtype=float))


def _law_key(law: Distribution) -> str:
    import json

    return json.dumps(law.to_config(), sort_keys=True)


def level_functions(z: np.ndarray, thresholds, phase: int) -> np.ndarray:
    """A function of the values ``z`` negative in the phase ``phase`` of their levels (the
    phase ``k``: ``t_k < z <= t_{k+1}``), positive out of it and zero on its thresholds."""
    t = np.asarray(thresholds, dtype=float).reshape(-1)
    if not 0 <= int(phase) <= len(t):
        raise ValueError(f"phase {phase}: the phases of this structure are 0 to {len(t)}")
    z = np.asarray(z, dtype=float)
    out = np.full(z.shape, -np.inf)
    if phase > 0:
        out = np.maximum(out, t[phase - 1] - z)
    if phase < len(t):
        out = np.maximum(out, z - t[phase])
    return out


@register_kind
class MosaicRandomFunction(Microstructure):
    """The sum of the values of the cells of one or more arrangements of planes (each term
    its planes, their keys, the law of its values and a salt), and its thresholds."""

    kind = "mosaic_function"
    pointwise = True
    lipschitz = None

    def __init__(self, domain: Domain, terms, thresholds, **kwargs) -> None:
        super().__init__(domain, **kwargs)
        self.terms = []
        for t in terms:
            planes = Hyperplanes(np.asarray(t["normals"], dtype=float).reshape(-1, 3),
                                 t["offsets"], np.asarray(t["keys"], dtype=np.uint64),
                                 t.get("periods"))  # fmt: skip
            law = t["values"]
            if not isinstance(law, Distribution):
                law = distribution_from_config(law, "values")
            self.terms.append({"planes": planes, "values": law, "salt": int(t["salt"])})
        self.thresholds = np.asarray(thresholds, dtype=float).reshape(-1)

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    def _term_values(self, term, keys: np.ndarray) -> np.ndarray:
        flat = np.ascontiguousarray(keys.reshape(-1), dtype=np.uint64)
        u = np.empty(len(flat))
        _uniforms(flat, np.uint64(term["salt"]), u)
        table = _table(_law_key(term["values"]), term["salt"])
        idx = np.minimum((u * _TABLE).astype(np.int64), _TABLE - 1)
        return table[idx].reshape(keys.shape)

    def _grid_keys(self, planes: Hyperplanes, grid: Grid) -> np.ndarray:
        keys = np.empty(grid.shape, dtype=np.uint64)
        phase = np.empty(grid.shape, dtype=np.uint8)
        dist = np.empty(grid.shape, dtype=np.float64)
        _kernels.grid_cells(np.asarray(grid.origin, float), np.asarray(grid.spacing, float),
                            np.asarray(grid.shape, dtype=np.int64), planes.normals,
                            planes.offsets, planes.keys, planes.periods, np.uint64(0),
                            np.array([1.0]), 0.0, keys, phase, dist)  # fmt: skip
        return keys

    def _field_on(self, grid: Grid) -> np.ndarray:
        z = np.zeros(grid.shape)
        for term in self.terms:
            z += self._term_values(term, self._grid_keys(term["planes"], grid))
        return z

    def field(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function at the centres of the voxels (float32)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        return VoxelImage.from_grid(self._field_on(grid).astype(np.float32), grid, name="field",
                                    metadata=self.image_metadata())  # fmt: skip

    def values_at(self, points) -> np.ndarray:
        """The function at points (rows)."""
        pts = np.ascontiguousarray(points, dtype=float).reshape(-1, 3)
        if self.domain.periodic:
            pts = self.domain.wrap(pts)
        z = np.zeros(len(pts))
        for term in self.terms:
            z += self._term_values(term, term["planes"].cell_keys(pts))
        return z

    def _phases(self, z: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.thresholds, z, side="left").astype(np.uint8)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._phases(self._field_on(grid))
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._phases(self._field_on(fine)) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phases_at(self, points) -> np.ndarray:
        return self._phases(self.values_at(points))

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def implicit_phases(self) -> list[int]:
        return list(range(len(self.thresholds) + 1))

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        """A function negative in the phase (the levels of the function: piecewise
        constant over the cells)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = level_functions(self._field_on(grid), self.thresholds, int(phase))
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        if len(self.thresholds) != 1:
            raise NotImplementedError("several phases: the functions of the phases "
                                      "(phase_level_set)")  # fmt: skip
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        z = self.values_at(points)
        return {k: level_functions(z, self.thresholds, k) for k in self.implicit_phases()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    def summary(self) -> dict:
        return {"n_terms": self.n_terms,
                "n_planes": int(sum(len(t["planes"]) for t in self.terms))}  # fmt: skip

    def _geometry(self) -> dict:
        terms = []
        for t in self.terms:
            p = t["planes"]
            entry = {"normals": p.normals.tolist(), "offsets": p.offsets.tolist(),
                     "keys": [f"{int(k):016x}" for k in p.keys],
                     "values": t["values"].to_config(), "salt": str(t["salt"])}  # fmt: skip
            if np.any(p.periods > 0):
                entry["periods"] = p.periods.tolist()
            terms.append(entry)
        return {"terms": terms, "thresholds": self.thresholds.tolist()}

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        terms = []
        for t in geometry["terms"]:
            terms.append({"normals": t["normals"], "offsets": t["offsets"],
                          "keys": np.array([int(k, 16) for k in t["keys"]], dtype=np.uint64),
                          "periods": t.get("periods"), "values": t["values"],
                          "salt": int(t["salt"])})  # fmt: skip
        return cls(domain, terms, geometry["thresholds"], **kwargs)


@lru_cache(maxsize=16)
def _sum_draws(model: MosaicFunction) -> np.ndarray:
    """10^6 draws of the sum of the values of the terms (sorted)."""
    rng = np.random.default_rng(20211)
    total = np.zeros(10**6)
    for law in model.laws():
        total += law.sample(rng, 10**6)
    return np.sort(total)


@register
@dataclass(frozen=True)
class MosaicFunction(Model):
    """Mosaic random function (Jeulin 2021, ch. 8): the cells of Poisson planes, each of an
    independent value drawn from a law (the mosaic model, §8.4–8.5), or the sum of several
    independent Poisson mosaics ((8.26)–(8.27)); the phases are its levels."""

    name = "mosaic_function"
    family = "Random functions and reconstructions"
    phases: ClassVar[dict[int, str]] = {0: "below the threshold", 1: "above the threshold"}
    count_label = "planes"

    surface_densities: tuple[float, ...] = param(
        (1.0,), doc="Area of the planes per unit volume of each mosaic summed (one term: one "
        "mosaic)", kind="floats", unit="1/length",
    )  # fmt: skip
    values: tuple[Distribution, ...] = param(
        ({"type": "uniform", "low": 0.0, "high": 1.0},), doc="Law of the values of the cells of "
        "each mosaic (one law for all the terms, or one per term)", kind="distributions",
    )  # fmt: skip
    axes: tuple[float, ...] | None = param(
        None, doc="Planes normal to the axes x, y, z with these shares (Poisson cuboids, "
        "periodic in a periodic box); isotropic planes by default", kind="floats",
    )  # fmt: skip
    thresholds: tuple[float, ...] | None = param(
        None, doc="Thresholds of the phases (increasing)", kind="floats"
    )
    volume_fraction: float | None = param(
        None, doc="Fraction of phase 1, above one threshold (sets it)", kind="fraction"
    )
    phase_fractions: tuple[float, ...] | None = param(
        None, doc="Fractions of the phases 0, 1, ... from the lowest values (set the "
        "thresholds)", kind="floats",
    )  # fmt: skip

    def _validate(self) -> None:
        g = np.asarray(self.surface_densities, dtype=float)
        if g.ndim != 1 or len(g) < 1 or np.any(g <= 0):
            raise ValueError("surface_densities: positive numbers, one per mosaic")
        if len(self.values) not in (1, len(g)):
            raise ValueError("values: one law, or one per mosaic")
        if self.axes is not None:
            w = np.asarray(self.axes, dtype=float)
            if w.shape != (3,) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("axes: three non-negative shares (x, y, z), not all zero")
        given = [x is not None for x in (self.thresholds, self.volume_fraction,
                                         self.phase_fractions)]  # fmt: skip
        if sum(given) != 1:
            raise ValueError("give one of thresholds, volume_fraction or phase_fractions")
        if self.thresholds is not None:
            t = np.asarray(self.thresholds, dtype=float)
            if len(t) == 0 or np.any(np.diff(t) <= 0):
                raise ValueError("thresholds: increasing numbers")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.phase_fractions is not None:
            p = np.asarray(self.phase_fractions, dtype=float)
            if len(p) < 2 or np.any(p <= 0) or abs(p.sum() - 1.0) > 1e-6:
                raise ValueError("phase_fractions: two or more positive fractions summing to 1")

    # -- the terms ------------------------------------------------------------------------

    @property
    def n_terms(self) -> int:
        return len(self.surface_densities)

    def laws(self) -> list[Distribution]:
        """The law of the values of each term."""
        if len(self.values) == 1:
            return [self.values[0]] * self.n_terms
        return list(self.values)

    @property
    def supports_periodic(self) -> bool:  # type: ignore[override]
        return self.axes is not None

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return False

    def active_phases(self) -> dict[int, str]:
        n = self.n_phases
        if n == 2:
            return dict(self.phases)
        return {k: f"level {k}" for k in range(n)}

    @property
    def n_phases(self) -> int:
        if self.thresholds is not None:
            return len(self.thresholds) + 1
        if self.phase_fractions is not None:
            return len(self.phase_fractions)
        return 2

    def _shares(self) -> np.ndarray | None:
        if self.axes is None:
            return None
        w = np.asarray(self.axes, dtype=float)
        return w / w.sum()

    def chord_intensity(self, i: int = 0, direction=(1.0, 0.0, 0.0)) -> float:
        """``λ(v)``: the planes of the term ``i`` per unit length along a direction."""
        gamma = float(self.surface_densities[i])
        w = self._shares()
        v = np.asarray(direction, dtype=float)
        v = v / np.linalg.norm(v)
        if w is None:
            return 0.5 * gamma
        return gamma * float(np.sum(w * np.abs(v)))

    def _cut(self, i: int, h) -> np.ndarray:
        """The mean number of planes of the term ``i`` cutting the segments ``h`` (vectors,
        last axis 3, or lengths for isotropic planes)."""
        h = np.asarray(h, dtype=float)
        gamma = float(self.surface_densities[i])
        w = self._shares()
        if w is None:
            length = np.linalg.norm(h, axis=-1) if h.ndim and h.shape[-1] == 3 else np.abs(h)
            return 0.5 * gamma * length
        if not (h.ndim and h.shape[-1] == 3):
            raise ValueError("planes normal to the axes: give the vectors h")
        return gamma * np.sum(w * np.abs(h), axis=-1)

    def same_cell(self, h, i: int = 0) -> np.ndarray:
        """``r(h) = exp(-λ |h|)``: ``x`` and ``x + h`` in one cell of the term ``i`` (8.22)."""
        return np.exp(-self._cut(i, h))

    def three_in_cell(self, h1, h2, i: int = 0) -> np.ndarray:
        """``s(h_1, h_2) = exp(-(λ_1 + λ_2 + λ_12) / 2)``: ``x``, ``x + h_1`` and ``x + h_2`` in
        one cell (8.22), the halved numbers of planes cutting the sides of the triangle."""
        h1, h2 = np.asarray(h1, dtype=float), np.asarray(h2, dtype=float)
        return np.exp(-0.5 * (self._cut(i, h1) + self._cut(i, h2) + self._cut(i, h2 - h1)))

    # -- the law at a point --------------------------------------------------------------

    def mean(self) -> float:
        return float(sum(law.mean() for law in self.laws()))

    def variance(self) -> float:
        return float(sum(law.moment(2) - law.mean() ** 2 for law in self.laws()))

    def third_central(self, i: int | None = None) -> float:
        """``E[(Z - E Z)^3]`` of the term ``i`` (None: of the sum, the sum of the terms')."""
        laws = self.laws() if i is None else [self.laws()[i]]
        out = 0.0
        for law in laws:
            m = law.mean()
            out += law.moment(3) - 3.0 * m * law.moment(2) + 2.0 * m**3
        return float(out)

    def distribution(self, z) -> np.ndarray:
        """``G(z) = P(Z < z)``: the law of the values (one term), or the convolution of the
        laws of the terms (from 10^6 draws)."""
        z = np.asarray(z, dtype=float)
        if self.n_terms == 1:
            return np.asarray(self.laws()[0].cdf(z), dtype=float)
        draws = _sum_draws(self)
        return np.searchsorted(draws, z, side="left") / len(draws)

    def _quantile(self, q: float) -> float:
        if self.n_terms > 1:
            draws = _sum_draws(self)
            return float(draws[min(int(q * len(draws)), len(draws) - 1)])
        law = self.laws()[0]
        rng = np.random.default_rng(7)
        sample = np.sort(law.sample(rng, 200000))
        lo, hi = float(sample[0]) - 1e-9, float(sample[-1]) + 1e-9
        f = lambda z: float(law.cdf(np.asarray(z))) - q  # noqa: E731
        if f(lo) >= 0:
            return lo
        if f(hi) <= 0:
            return hi
        return float(brentq(f, lo, hi, xtol=1e-12))

    def field_thresholds(self) -> np.ndarray:
        """The thresholds of the phases (given, or set by the fractions)."""
        if self.thresholds is not None:
            return np.asarray(self.thresholds, dtype=float)
        if self.volume_fraction is not None:
            return np.array([self._quantile(1.0 - self.volume_fraction)])
        cums = np.cumsum(self.phase_fractions)[:-1]
        return np.array([self._quantile(float(c)) for c in cums])

    def phase_fraction(self, phase: int) -> float:
        t = self.field_thresholds()
        lo = 0.0 if phase == 0 else float(self.distribution(t[phase - 1] + 1e-12))
        hi = 1.0 if phase == len(t) else float(self.distribution(t[phase] + 1e-12))
        return hi - lo

    # -- two and three points (one term) --------------------------------------------------

    def bivariate(self, h, z1: float, z2: float, upper: bool = True) -> np.ndarray:
        """``P(Z(x) ≥ z_1, Z(x + h) ≥ z_2)`` (8.11), or ``P(Z(x) < z_1, Z(x + h) < z_2)``
        (8.12) with ``upper=False``: one mosaic."""
        if self.n_terms != 1:
            raise NotImplementedError("bivariate: one mosaic (sums: covariance, third_order)")
        r = self.same_cell(h)
        G = lambda z: float(self.distribution(z))  # noqa: E731
        if upper:
            T = lambda z: 1.0 - G(z)  # noqa: E731
            return r * T(max(z1, z2)) + (1.0 - r) * T(z1) * T(z2)
        return r * G(min(z1, z2)) + (1.0 - r) * G(z1) * G(z2)

    def covariance(self, h) -> np.ndarray:
        """The central covariance ``W_2(h) = Σ_i D^2[Z_i] r_i(h)`` ((8.14), (8.26))."""
        out = 0.0
        for i, law in enumerate(self.laws()):
            out = out + (law.moment(2) - law.mean() ** 2) * self.same_cell(h, i)
        return np.asarray(out, dtype=float)

    def third_order(self, h1, h2) -> np.ndarray:
        """``W_3(h_1, h_2) = Σ_i E[(Z_i - E Z_i)^3] s_i(h_1, h_2)`` ((8.19), (8.25),
        (8.27))."""
        out = 0.0
        for i in range(self.n_terms):
            out = out + self.third_central(i) * self.three_in_cell(h1, h2, i)
        return np.asarray(out, dtype=float)

    def segment_supremum(self, length, z: float, direction=(1.0, 0.0, 0.0)) -> np.ndarray:
        """``P(Z^∨(l) < z) = G(z) exp(-λ l (1 - G(z)))``: a segment of length ``l`` below
        ``z`` (8.28), one mosaic."""
        if self.n_terms != 1:
            raise NotImplementedError("segment laws: one mosaic")
        g = float(self.distribution(z))
        lam = self.chord_intensity(0, direction)
        return g * np.exp(-lam * np.asarray(length, dtype=float) * (1.0 - g))

    def segment_infimum(self, length, z: float, direction=(1.0, 0.0, 0.0)) -> np.ndarray:
        """``P(Z^∧(l) ≥ z) = T(z) exp(-λ l G(z))``: a segment of length ``l`` at or above
        ``z`` (8.29), one mosaic."""
        if self.n_terms != 1:
            raise NotImplementedError("segment laws: one mosaic")
        g = float(self.distribution(z))
        lam = self.chord_intensity(0, direction)
        return (1.0 - g) * np.exp(-lam * np.asarray(length, dtype=float) * g)

    # -- realizations --------------------------------------------------------------------

    def _check_domain(self, domain: Domain) -> None:
        if domain.periodic and self.axes is None:
            raise ValueError("model mosaic_function: infinite planes do not wrap around a "
                             "periodic box; use a non-periodic domain or axes")  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> MosaicRandomFunction:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        terms = []
        for gamma, law in zip(self.surface_densities, self.laws(), strict=True):
            planes = Hyperplanes.poisson(
                rng, domain.lower, domain.upper, float(gamma), axes=self.axes,
                periodic=domain.periodic, margin=2.0 / float(gamma),
            )  # fmt: skip
            terms.append({"normals": planes.normals, "offsets": planes.offsets,
                          "keys": planes.keys, "periods": planes.periods, "values": law,
                          "salt": int(rng.integers(0, 2**62))})  # fmt: skip
        return MosaicRandomFunction(domain, terms, self.field_thresholds(), model=self,
                                    seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The mean number of planes drawn about the box."""
        rho = 0.5 * float(np.linalg.norm(domain.lengths))
        return float(sum(2.0 * g * (rho + 2.0 / g) for g in self.surface_densities))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"field_mean": self.mean(), "field_variance": self.variance(),
               "field_third_central": self.third_central(),
               "chord_intensity": self.chord_intensity(0)}  # fmt: skip
        t = self.field_thresholds()
        for k in range(len(t) + 1):
            out[f"phase_{k}_fraction"] = self.phase_fraction(k)
        if len(t) == 1:
            out["volume_fraction"] = out["phase_1_fraction"]
        # the integral range of the covariance: Σ_i D^2[Z_i] 8π / λ_i^3 / D^2[Z] (isotropic)
        if self.axes is None and self.variance() > 0:
            pairs = zip(self.laws(), self.surface_densities, strict=True)
            ir = sum((law.moment(2) - law.mean() ** 2) * 8.0 * math.pi / (0.5 * float(g)) ** 3
                     for law, g in pairs)  # fmt: skip
            out["integral_range"] = float(ir / self.variance())
        return out
