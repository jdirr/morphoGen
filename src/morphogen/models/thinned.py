"""Independent thinnings of the units of a model by a retention field: the random models
that the designs of their intensity give (:mod:`morphogen.optimization.intensity`).

A realization of ``thinned`` is one of its ``model``, each of its units kept with the
probability ``p(c)`` of the retention field at its centre ``c``, independently of the
others. The units are those of the designs of units
(:class:`~morphogen.optimization.units.UnitSet`): the spheres of particles, the fibres (a
chain of segments being one fibre), the struts, or the grains of a tessellation (kept in
phase 1, the others in phase 0); the centre of a unit is the mean of its centres and ends,
that of a grain the mean of its germs. The thinning of Poisson germs of intensity ``λ``
keeps Poisson germs of intensity ``λ p(x)``, so that a Boolean model thinned is an
inhomogeneous Boolean model: a point ``x`` is covered by spheres of radius ``r`` with the
probability

    P(x ∈ X) = 1 - exp(-λ ∫_{B(x, r)} p(y) dy),

and the grains of a mosaic are of phase 1 with the probability ``p(g)`` at their germs.

The field is the trilinear interpolation of the values ``retention`` at the nodes of a
periodic grid over the box ``field_origin + [0, field_size]``, which repeats beyond it (the
design of a periodic cell), or one number for a uniform thinning (that of probability ``p``
keeps the Boolean model of intensity ``λ p``). The threshold ``u`` of each unit, uniform in
[0, 1), comes from a stream of its own of the seed, so that one seed gives the same
realization of the model and the same thinning of it: a unit is kept when ``u < p(c)``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain
from morphogen.models.base import Microstructure, Model, param, register
from morphogen.seeding import SeedLike, describe_seed

#: The spawn key of the stream of the thresholds of the units, after that of the seed (the
#: realization of the model thinned draws from the seed itself)
THRESHOLDS = 7461


def retention_matrix(points, shape, origin, size):
    """The weights of the trilinear interpolation of a periodic field of ``shape`` nodes
    over the box ``origin + [0, size]`` (repeating beyond it) at ``points`` (n x 3): a
    sparse matrix of n rows and a column for each node (``x`` slowest, ``z`` fastest)."""
    from scipy import sparse

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    m = np.asarray(shape, dtype=np.int64).reshape(3)
    t = np.mod((points - np.asarray(origin, dtype=float)) / np.asarray(size, dtype=float), 1.0)
    t = t * m
    lo = np.floor(t).astype(np.int64)
    f = t - lo
    lo %= m  # t may round up to m
    hi = (lo + 1) % m
    n = len(points)
    rows, cols, vals = [], [], []
    for corner in itertools.product((0, 1), repeat=3):
        idx = [hi[:, a] if c else lo[:, a] for a, c in enumerate(corner)]
        w = np.prod([f[:, a] if c else 1.0 - f[:, a] for a, c in enumerate(corner)], axis=0)
        rows.append(np.arange(n))
        cols.append((idx[0] * m[1] + idx[1]) * m[2] + idx[2])
        vals.append(w)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, int(m.prod())),
    )  # duplicates (one node along an axis) add up


def _sequence(seed: SeedLike) -> np.random.SeedSequence:
    """The seed sequence of a seed (an integer, a sequence, or None for fresh entropy)."""
    if isinstance(seed, np.random.SeedSequence):
        return seed
    if seed is None:
        return np.random.SeedSequence()
    if isinstance(seed, bool) or int(seed) != seed or int(seed) < 0:
        raise ValueError(f"seed: expected a non-negative integer, got {seed!r}")
    return np.random.SeedSequence(int(seed))


def thresholds_stream(seed: SeedLike) -> np.random.Generator:
    """The generator of the thresholds of the units of the realization of ``seed`` (a
    stream of its own: the realization of the model draws from the seed itself)."""
    ss = _sequence(seed)
    return np.random.default_rng(
        np.random.SeedSequence(entropy=ss.entropy, spawn_key=(*ss.spawn_key, THRESHOLDS))
    )


@register
@dataclass(frozen=True)
class ThinnedModel(Model):
    """The units of a model (spheres, fibres, struts or the grains of a tessellation, in a
    periodic box) each kept with the probability of a retention field at its centre,
    independently (see the module): a Boolean model thinned so is an inhomogeneous
    Boolean model, of intensity ``λ p(x)``."""

    name: ClassVar[str] = "thinned"
    family = "Point processes and Boolean models"
    count_label: ClassVar[str] = "units"

    model: Model | None = param(
        None,
        doc="The model whose units are thinned: spheres, fibres, struts, or the grains of a "
        "tessellation",
        kind="model",
    )
    retention: float | tuple = param(
        1.0,
        doc="The probability of keeping a unit: one number, or its values at the nodes of a "
        "periodic grid (nested lists along x, then y, then z)",
        kind="json",
    )
    field_size: float | tuple[float, float, float] = param(
        1.0, doc="The edges of the box of the field, which repeats beyond it", kind="vector",
        unit="length",
    )  # fmt: skip
    field_origin: float | tuple[float, float, float] = param(
        0.0, doc="The lower corner of the box of the field", kind="vector", unit="length"
    )

    def _validate(self) -> None:
        if self.model is None:
            raise ValueError("model: the model whose units are thinned")
        values = self.retention_values()
        if not np.all(np.isfinite(values)) or values.min() < 0.0 or values.max() > 1.0:
            raise ValueError("retention: probabilities in [0, 1]")
        size = np.broadcast_to(np.asarray(self.field_size, dtype=float), (3,))
        if not np.all(np.isfinite(size)) or size.min() <= 0.0:
            raise ValueError("field_size: positive edges")
        origin = np.asarray(self.field_origin, dtype=float)
        if origin.size not in (1, 3) or not np.all(np.isfinite(origin)):
            raise ValueError("field_origin: a point (three numbers) or one number")

    def retention_values(self) -> np.ndarray:
        """The values of the field at the nodes of its grid (``nx`` x ``ny`` x ``nz``; one
        node for a uniform thinning)."""
        try:
            values = np.asarray(self.retention, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("retention: a number or nested lists of numbers") from None
        if values.ndim == 0:
            return values.reshape(1, 1, 1)
        if values.ndim != 3 or min(values.shape) < 1:
            raise ValueError("retention: a number or a grid of nodes (nested lists x, y, z)")
        return values

    def retention_at(self, points) -> np.ndarray:
        """The probability of keeping a unit centred at each of ``points`` (n x 3)."""
        values = self.retention_values()
        matrix = retention_matrix(
            points,
            values.shape,
            np.broadcast_to(np.asarray(self.field_origin, dtype=float), (3,)),
            np.broadcast_to(np.asarray(self.field_size, dtype=float), (3,)),
        )
        return matrix @ values.ravel()

    # -- what depends on the model thinned ---------------------------------------------------

    @property
    def supports_periodic(self) -> bool:
        return self.model is None or self.model.supports_periodic

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.model is None or self.model.has_level_set

    @property
    def meshed_by_grains(self) -> bool:  # type: ignore[override]
        return self.model is not None and self.model.meshed_by_grains

    @property
    def oriented(self) -> bool:
        return self.model is not None and self.model.oriented

    def active_phases(self) -> dict[int, str]:
        """The two of the units alone: what is left of a tessellation is phase 0, whatever the
        phases of its grains, and so are the aggregates of Cox spheres."""
        if self.meshed_by_grains:
            return {0: "removed grains", 1: "kept grains"}
        names = self.model.active_phases()
        return {k: names.get(k, f"phase {k}") for k in (0, 1)}

    def expected_count(self, domain: Domain) -> float | None:
        """The mean number of units kept: that of the model times the mean retention, for
        a uniform thinning (None otherwise, or when the model's is unknown)."""
        values = self.retention_values()
        count = self.model.expected_count(domain)
        if count is None or values.size != 1:
            return None
        return float(count) * float(values.ravel()[0])

    def thinning(self, domain: Domain, seed: SeedLike = None):
        """The units of a realization of the model (a
        :class:`~morphogen.optimization.units.UnitSet`), the mask of those kept and the
        description of the seed (None for a generator, used as it is)."""
        from morphogen.optimization.units import UnitSet

        self._check_domain(domain)
        if not domain.periodic:
            raise ValueError("thinned: a periodic domain (the units of a periodic box)")
        if isinstance(seed, np.random.Generator):  # the model, then the thresholds from it
            base = self.model.generate(domain, seed)
            rng, info = seed, None
        else:
            ss = _sequence(seed)
            base = self.model.generate(domain, ss)
            rng, info = thresholds_stream(ss), describe_seed(ss)
        units = UnitSet(base)
        return units, rng.random(units.n) < self.retention_at(units.anchors()), info

    def generate(self, domain: Domain, seed: SeedLike = None) -> Microstructure:
        """One realization of the model, its units thinned (a periodic domain)."""
        units, kept, info = self.thinning(domain, seed)
        return units.realize(kept, model=self, seed=info)
