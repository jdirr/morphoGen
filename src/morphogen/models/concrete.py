"""Concrete as Poisson polyhedra of several sizes packed without overlap (Jeulin 2021, §7.7;
Escoda et al. 2015).

**The aggregates.** Each class of aggregates (sand, fine gravels, gravels) is a population
of typical Poisson polyhedra, the cells of isotropic Poisson planes of a chord intensity
``λ_i`` (planes met per unit length of a line), sampled exactly
(:func:`~morphogen.models.polyhedra.typical_poisson_polyhedron`), and sieved: a polyhedron
is kept in class ``i`` when the radius of its largest inscribed ball, the size of the
largest ball that opens it, lies between the sieves ``Λ_(i-1)`` and ``Λ_i`` (``Λ_0 = 0``,
the last class open). The classes take the shares ``w_i`` of the volume of the aggregates.

**The packing.** The polyhedra are placed one after another, where they overlap none placed
before: by random sequential addition (``packing: addition``,
:func:`~morphogen.models.particles.random_addition`, the largest bounding radii first, their
axes kept), or by the book's sequential absorption (``packing: absorption``,
:func:`~morphogen.models.particles.sequential_absorption`, in the order of their decreasing
volumes): each set at a uniform point with uniform axes (the law of a typical Poisson
polyhedron is isotropic) and moved along a uniform direction to the contact of another,
towards it when it is free, away from the one it overlaps otherwise. The absorption packs
more than the addition before both jam: 42.9 % of identical cubes against 38.1 %, and the
default classes to 45 % in a periodic box of side 8 against 30 % (36 % when the polyhedra of
the largest bounding radii go first). The book's 64 % (68.7 % before the disconnection of
the aggregates by a watershed, its tests of overlap made on voxels) asks for its wide range
of sizes (sand from 0 to 2.41 mm of inscribed radius, gravels to 10 mm) in a box of many
gravels; here the large polyhedra jam first.

**The granulometry of the book's fit** (Eq. 7.35, Fig. 7.7). The size distribution by
openings of the mix is that of three truncated populations of Poisson polyhedra, each the
opening size distribution ``G_i`` of its cells (:func:`~morphogen.models.poisson_mosaic.
opening_survival`, the corrected Eq. 7.35) restricted to its interval of sizes:
``G(r) = Σ_i w_i (G_i(min(r, Λ_i)) - G_i(Λ_(i-1)))⁺ / (G_i(Λ_i) - G_i(Λ_(i-1)))``. The
book's fit: ``λ_3 = 0.518``, ``0.0695`` and ``0.0418`` per mm in its units (``λ = π λ_3``: 1.63,
0.218 and 0.131 per mm here), ``Λ_1 = 2.41`` mm, ``Λ_2 = 6.15`` mm, shares 0.41, 0.17, 0.42.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import ConvexHull

from morphogen._halfspaces import largest_ball, unit_scale
from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register
from morphogen.models.particles import (
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    random_addition,
    sequential_absorption,
)
from morphogen.models.poisson_mosaic import opening_survival
from morphogen.models.polyhedra import _facets, typical_poisson_polyhedron
from morphogen.seeding import SeedLike, make_rng


def inradius(vertices) -> tuple[np.ndarray, float]:
    """The centre and radius of the largest ball inside the hull of ``vertices``."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    return _inradius(v, unit_scale(float(np.ptp(v, axis=0).max())))


def _inradius(vertices: np.ndarray, unit: float) -> tuple[np.ndarray, float]:
    """:func:`inradius`, computed on ``unit`` times the ``vertices``."""
    n, d = _facets(vertices, unit)
    centre, radius = largest_ball(n, d * unit, np.ones(len(n)))
    if radius <= 0.0:
        return vertices.mean(axis=0), 0.0
    return centre / unit, radius / unit


log = logging.getLogger("morphogen")

#: Most polyhedra drawn for a class
_DRAWS = 200_000


def _at_most(volumes: list[float], tries: int, typical: float) -> float:
    """The volume that ``_DRAWS`` draws would give at most, from the ``volumes`` of the polyhedra
    kept in the first ``tries``: three times what they give with a pace three standard deviations
    above the one they show, and with six polyhedra of the ``typical`` volume that are late. The
    volumes have long tails, their largest ones come late: without this factor, one class in six of
    those that the draws just fill would be taken for one that they do not; with it, none in
    thousands."""
    v = np.asarray(volumes)
    pace = v.sum() + 3.0 * math.sqrt((v**2).sum()) + 6.0 * typical
    return 3.0 * float(v.sum() + pace * (_DRAWS / tries - 1.0))


@register
@dataclass(frozen=True)
class Concrete(Model):
    """Concrete of Poisson polyhedra (Jeulin 2021, §7.7): classes of aggregates, each of
    typical Poisson polyhedra of a chord intensity sieved by the radius of their largest
    inscribed ball, packed without overlap, the largest first, in a matrix (by random
    addition or by the book's sequential absorption)."""

    name = "concrete"
    family = "Tessellations and polycrystals"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "aggregates"}
    count_label = "aggregates"
    oriented: ClassVar[bool] = True

    volume_fraction: float = param(0.3, doc="Volume fraction of the aggregates", kind="fraction")
    chord_intensities: tuple[float, ...] = param(
        (2.5, 1.4, 0.9), doc="Chord intensity of the Poisson planes of each class (planes met "
        "per unit length; π times the book's λ_3)", kind="floats", unit="1/length",
    )  # fmt: skip
    shares: tuple[float, ...] = param(
        (0.41, 0.17, 0.42), doc="Share of each class in the volume of the aggregates",
        kind="floats",
    )  # fmt: skip
    sieves: tuple[float, ...] = param(
        (0.25, 0.45), doc="The sieves between the classes: bounds of the radius of the largest "
        "inscribed ball", kind="floats", unit="length",
    )  # fmt: skip
    gap: float = param(0.0, doc="Least distance between two aggregates", unit="length")
    packing: str = param(
        "addition", doc="addition (random sequential addition, the axes kept) or absorption "
        "(the book's sequential absorption: each polyhedron moved to the contact of another)",
        kind="str",
    )  # fmt: skip
    max_attempts: int = param(400_000, doc="Most trials of the packing", kind="int")

    def _validate(self) -> None:
        check_fraction(self.volume_fraction, "volume_fraction")
        lam = np.asarray(self.chord_intensities, dtype=float)
        w = np.asarray(self.shares, dtype=float)
        s = np.asarray(self.sieves, dtype=float)
        if len(lam) < 1 or len(w) != len(lam) or len(s) != len(lam) - 1:
            raise ValueError("shares: one per class; sieves: one between two classes")
        if np.any(lam <= 0) or np.any(w < 0) or abs(w.sum() - 1.0) > 1e-9:
            raise ValueError("chord_intensities positive; shares non-negative, summing to 1")
        if np.any(s <= 0) or np.any(np.diff(s) <= 0):
            raise ValueError("sieves: positive and increasing")
        check_positive(self.gap, "gap", allow_zero=True)
        if self.packing not in ("addition", "absorption"):
            raise ValueError(f"packing: addition or absorption, got {self.packing!r}")

    def bounds(self, i: int) -> tuple[float, float]:
        s = (0.0, *(float(v) for v in self.sieves), math.inf)
        return s[i], s[i + 1]

    def _draw(self, rng, i: int, volume: float, largest: float) -> list:
        """The polyhedra of class ``i``, of this ``volume`` in all, none with a vertex farther than
        ``largest`` from the centre of its ball; refused once ``_DRAWS`` draws would not do."""
        polys, total, tries, larger, told = [], 0.0, 0, 0, False
        lo, hi = self.bounds(i)
        lam = float(self.chord_intensities[i])
        unit = unit_scale(1.0 / lam)

        def why() -> str:
            if larger > len(polys):
                return (f"{larger} of the {larger + len(polys)} polyhedra of class {i} are larger "
                        "than a quarter of the shortest side of the periodic box "
                        f"({4.0 * largest:g}); lengthen it or raise the chord "
                        "intensity")  # fmt: skip
            return (f"class {i} yields too few polyhedra between its sieves; widen them or change "
                    "its chord intensity")  # fmt: skip

        if volume > 0.0 and largest <= lo:
            raise ValueError(f"concrete: the sieve of class {i} ({lo:g}) is not below a quarter of "
                             f"the shortest side of the periodic box ({4.0 * largest:g}); lengthen "
                             "it or lower the sieve")  # fmt: skip
        # the radius of the ball of a polyhedron is exponential, of mean 1 / (4 lam)
        if volume > 0.0 and _DRAWS * math.exp(-4.0 * lam * lo) < 0.01:
            raise ValueError(f"concrete: {why()}")
        # about the mean volume of the polyhedra just above a sieve, flat and long where it is thin;
        # that of the flat and long ones, which hold most of the volume, below a sieve; and that of
        # those that fit the box
        if lo > 0.0:
            typical = min(24.0 * lo**3 + lo**2 / lam, largest**3)
        else:
            typical = min(hi**2 / lam, 2.0 / lam**3, largest**3 / 32.0)
        volumes: list[float] = []
        while total < volume:
            if tries and tries % 5000 == 0:
                if tries == _DRAWS or _at_most(volumes, tries, typical) < volume:
                    raise ValueError(f"concrete: {why()}")
                if not told and tries >= 20_000 and total * _DRAWS < 0.5 * tries * volume:
                    log.warning("concrete: after %d draws of %d at most, %s", tries, _DRAWS, why())
                    told = True
            tries += 1
            p = typical_poisson_polyhedron(rng, lam)
            if float(np.ptp(p, axis=0).min()) < 2.0 * lo:  # (too thin for a ball of this radius)
                continue
            centre, rho = _inradius(p, unit)
            if not lo <= rho < hi:
                continue
            p = p - centre
            if float(np.max(np.linalg.norm(p, axis=1))) > largest:
                larger += 1
                continue
            polys.append(p)
            volumes.append(float(ConvexHull(p).volume))
            total += volumes[-1]
        return polys

    def generate(self, domain: Domain, seed: SeedLike = None) -> ParticleStructure:
        rng, seed_info = make_rng(seed)
        target = float(self.volume_fraction) * domain.volume
        largest = 0.25 * float(np.min(domain.lengths)) if domain.periodic else math.inf
        polys, classes = [], []
        for i, w in enumerate(self.shares):
            got = self._draw(rng, i, float(w) * target, largest)
            polys += got
            classes += [i] * len(got)
        n = len(polys)
        vols = np.array([ConvexHull(p).volume for p in polys]) if n else np.zeros(0)
        table = PolyhedronTable.build(polys)
        bodies = Bodies(np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)), np.ones(n),
                        np.arange(n), np.ones(n), np.full(n, K.POLYHEDRON),
                        np.tile([1.0, 1.0, 1.0, 1.0], (n, 1)), np.zeros((n, 3)),
                        np.tile(np.eye(3), (n, 1, 1)), np.arange(n), table)  # fmt: skip
        try:
            if self.packing == "absorption":
                pos, bodies.rotations = sequential_absorption(
                    bodies, domain.lengths, periodic=domain.periodic, gap=float(self.gap),
                    rng=rng, max_attempts=int(self.max_attempts), order=np.argsort(-vols),
                )  # fmt: skip
            else:
                pos = random_addition(bodies, domain.lengths, periodic=domain.periodic,
                                      gap=float(self.gap), rng=rng,
                                      max_attempts=int(self.max_attempts))  # fmt: skip
        except RuntimeError as exc:
            raise ValueError(f"concrete: {exc}") from None
        bodies.centers = np.asarray(domain.lower) + pos
        micro = ParticleStructure(domain, bodies, 0, model=self, seed=seed_info)
        counts = {f"class_{i}": int(np.sum(np.asarray(classes) == i))
                  for i in range(len(self.shares))}  # fmt: skip
        micro.metadata["summary"] = {
            "aggregates": n,
            **counts,
            "aggregate_fraction": float(vols.sum() / domain.volume),
        }
        return micro

    def granulometry(self, r) -> np.ndarray:
        """``G(r)``, the size distribution by openings of the mix of the truncated classes,
        the fit of the book's Fig. 7.7 (module docstring)."""
        r = np.asarray(r, dtype=float)
        out = np.zeros(r.shape)
        for i, w in enumerate(self.shares):
            lam = float(self.chord_intensities[i])
            lo, hi = self.bounds(i)

            def g(x, lam=lam):
                return 1.0 - opening_survival(np.asarray(x, dtype=float), 2.0 * lam, 3)

            top = 1.0 if math.isinf(hi) else float(g(hi))
            span = top - float(g(lo))
            part = (g(np.minimum(r, hi)) - float(g(lo))) / span if span > 0 else 0.0
            out += float(w) * np.clip(part, 0.0, 1.0)
        return out

    def expected_count(self, domain: Domain) -> float:
        return (
            float(self.volume_fraction)
            * domain.volume
            / sum(
                float(w) * 6.0 / (math.pi * float(lam) ** 3)
                for w, lam in zip(self.shares, self.chord_intensities, strict=True)
            )
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"volume_fraction": float(self.volume_fraction),
               "volume_fraction_1": float(self.volume_fraction),
               "volume_fraction_0": 1.0 - float(self.volume_fraction)}  # fmt: skip
        for i, lam in enumerate(self.chord_intensities):
            out[f"class_{i}_mean_cell_volume"] = 6.0 / (math.pi * float(lam) ** 3)
            out[f"class_{i}_share"] = float(self.shares[i])
        return out


__all__ = ["Concrete", "inradius"]
