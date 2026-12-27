"""Long parallel fibres of kidney-shaped section: the carbon fibres spun into a coagulating
bath, whose sections are beans rather than discs.

A kidney is a circular arc thickened on both sides: the points closer than ``t`` to an arc of
radius ``rho`` that turns by the angle ``bend``. With the ``aspect_ratio`` ``a`` of its developed
length (the arc and its two round ends) to its thickness, the arc is ``l = 2 t (a - 1)`` long and
``rho = l / bend``; no thicker than its radius of curvature (``bend <= 2 (a - 1)``) and turning
by half a turn at most, it never folds upon itself, and its area and perimeter are those of a
straight capsule (the theorem of Pappus and Guldin)::

    A = 2 t l + pi t^2,    P = 2 l + 2 pi t

A disc for ``a = 1``, a capsule for ``bend = 0``. The sections are packed without overlap, their
directions free, by a Monte Carlo of hard bodies (:mod:`morphogen.kernels.kidneys`): placed
small, then shaken and grown together to their sizes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models import shapes as S
from morphogen.models.base import Model, param, register
from morphogen.models.planar import plane_axes
from morphogen.seeding import SeedLike, make_rng

#: The largest volume fraction of the random packings
RANDOM_LIMIT = 0.75
#: The volume fraction of the sections where they are first placed, one after another
START_FRACTION = 0.2
#: The most that the sections grow at once
GROWTH = 0.02
#: A bend below this one (radians) is taken as this one: a capsule within 1e-7 of its length
SMALLEST_BEND = 1e-6


def kidney(radius: float, aspect_ratio: float, bend: float) -> dict[str, float]:
    """The kidney of the area of a disc of ``radius``: its half ``thickness``, the ``length`` of
    its arc, the ``curvature`` radius and the ``half_angle`` (radians) of the arc, the distance
    ``centre`` from the centre of the arc to the centroid, the radius ``reach`` of the disc about
    the centroid that holds it, its ``area``, ``perimeter``, ``chord`` (its size across its
    ends) and ``height`` (its size along the axis of symmetry); ``bend`` in degrees."""
    q = 2.0 * (aspect_ratio - 1.0)  # the length of the arc over the half thickness
    t = radius * math.sqrt(math.pi / (2.0 * q + math.pi))
    length = q * t
    turn = max(math.radians(bend), SMALLEST_BEND)
    rho = length / turn if q > 0.0 else t
    half = 0.5 * turn if q > 0.0 else 0.0
    area = 2.0 * t * length + math.pi * t * t
    # the first moment along the axis of symmetry: the arc and its two half discs
    band = 2.0 * math.sin(half) * ((rho + t) ** 3 - (rho - t) ** 3) / 3.0
    ends = math.pi * t * t * (rho * math.cos(half) - 4.0 * t / (3.0 * math.pi) * math.sin(half))
    centre = (band + ends) / area
    far = math.hypot(rho * math.cos(half) - centre, rho * math.sin(half))
    return {
        "thickness": t,
        "length": length,
        "curvature": rho,
        "half_angle": half,
        "centre": centre,
        "reach": t + max(far, abs(rho - centre)),
        "area": area,
        "perimeter": 2.0 * length + 2.0 * math.pi * t,
        "chord": 2.0 * rho * math.sin(half) + 2.0 * t,
        "height": rho * (1.0 - math.cos(half)) + 2.0 * t,
    }


@register
@dataclass(frozen=True)
class KidneyFibers(Model):
    """Long parallel fibres of kidney-shaped section: the beans of the carbon fibres spun into a
    coagulating bath, packed at random in the plane normal to ``axis``.

    The section is a circular arc thickened on both sides (:func:`kidney`): its area is that of
    a disc of ``radius`` (a number, or a law: one per fibre), its developed length
    ``aspect_ratio`` times its thickness, and its arc turns by ``bend`` degrees (at most 180, and
    ``2 (aspect_ratio - 1)`` radians: no thicker than its radius of curvature); 1, a disc; a bend
    of 0, a capsule. The defaults are those measured on the fibres of a ply
    (:mod:`morphogen.validation.carbon_ply`).

    The sections, their directions uniform, are placed one after another at a fraction of 0.2,
    then shaken, each moved and turned at random where it comes no closer than ``min_gap`` to
    its neighbours (their distances exact), and grown together by up to 2 % after each sweep,
    until they have their sizes: a volume fraction of 0.75 at most.

    The fibres cross the box; a domain that is not periodic is a window of a periodic packing
    larger by the reach of a fibre. The volume fraction ``n E[A] / S``, the specific surface
    ``p E[P] / E[A]`` and the number of fibres per unit area are exact.
    """

    name = "kidney_fibers"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "fibres"}
    count_label = "fibres"

    radius: Distribution = param(
        Constant(0.5),
        doc="Radius of the disc of the same area as the section, one per fibre",
        kind="distribution",
        unit="length",
    )
    volume_fraction: float | None = param(None, doc="Volume fraction of fibres", kind="fraction")
    number: int | None = param(None, doc="Number of fibres in the generation box", kind="int")
    aspect_ratio: float = param(
        1.9, doc="Developed length of the section over its thickness (1: a disc)"
    )
    bend: float = param(
        85.0, doc="Angle by which the section turns from one end to the other (0: a capsule)",
        unit="deg",
    )  # fmt: skip
    axis: int = param(2, doc="Axis of the fibres (0: x, 1: y, 2: z)", kind="int")
    min_gap: float = param(0.0, doc="Minimal distance between fibre surfaces", unit="length")
    max_sweeps: int = param(100_000, doc="Maximal number of sweeps of the packing", kind="int")

    def _validate(self) -> None:
        exactly_one("volume_fraction", self.volume_fraction, "number", self.number)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
            if self.volume_fraction > RANDOM_LIMIT:
                raise ValueError(f"volume_fraction: at most {RANDOM_LIMIT:g} (a random packing)")
        elif self.number < 0:
            raise ValueError("number: must be non-negative")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not 1.0 <= self.aspect_ratio <= 20.0:
            raise ValueError("aspect_ratio: from 1 (a disc) to 20")
        if not 0.0 <= self.bend <= 180.0:
            raise ValueError("bend: from 0 to 180 degrees")
        if self.aspect_ratio > 1.0:
            largest = math.degrees(2.0 * (self.aspect_ratio - 1.0))
            if self.bend > largest * (1.0 + 1e-12):
                raise ValueError(
                    f"bend: at most {largest:.4g} degrees for this aspect_ratio (the section "
                    "would be thicker than its radius of curvature)"
                )
        check_positive(self.min_gap, "min_gap", allow_zero=True)
        if self.max_sweeps < 1:
            raise ValueError("max_sweeps: must be positive")

    def section(self, radius: float = 1.0) -> dict[str, float]:
        """The section of a fibre of ``radius`` (:func:`kidney`)."""
        return kidney(radius, self.aspect_ratio, self.bend)

    # -- packing -------------------------------------------------------------------------------

    def _radii(self, rng, area: float) -> np.ndarray:
        if self.number is not None:
            return self.radius.sample(rng, int(self.number))
        # as many fibres as the fraction needs, the last one kept when it brings it closer
        goal = self.volume_fraction * area
        mean = math.pi * self.radius.moment(2)
        n = int(1.2 * goal / mean) + 16
        radii = self.radius.sample(rng, n)
        while math.pi * float(np.sum(radii**2)) < goal:
            radii = np.concatenate([radii, self.radius.sample(rng, n)])
        filled = np.cumsum(math.pi * radii**2)
        k = int(np.searchsorted(filled, goal))
        before = filled[k - 1] if k else 0.0
        return radii[: k + 1 if filled[k] - goal < goal - before else k]

    def _pack(self, rng, radii, box) -> tuple[np.ndarray, np.ndarray, int]:
        """The centroids and the directions of the sections, and the sweeps of the packing."""
        from morphogen.kernels import kidneys as K

        n = len(radii)
        s = self.section()
        arc = np.array([s["curvature"], s["half_angle"], s["thickness"], s["centre"], s["reach"]])
        gap = float(self.min_gap)
        reach = 2.0 * s["reach"] * float(radii.max()) + gap
        if box.min() < 2.0 * reach:
            raise ValueError(
                f"kidney_fibers: the section of the box ({box.min():g} across) must exceed twice "
                f"the reach of two fibres, {2.0 * reach:g}"
            )
        cells = np.maximum(1, np.minimum(np.floor(box / reach), 512)).astype(np.int64)
        p = math.pi * float(np.sum(radii**2)) / float(box[0] * box[1])
        scale = min(1.0, math.sqrt(START_FRACTION / p))
        x, phi = np.empty((n, 2)), rng.uniform(0.0, 2.0 * math.pi, n)
        order = np.argsort(-radii, kind="stable")
        head = radii[order]
        for k in range(n):  # one after another, the largest first
            for _ in range(10_000):
                x[k] = rng.random(2) * box
                if K.clear(k, x[: k + 1], phi[: k + 1], head[: k + 1], scale, gap, arc, box):
                    break
            else:
                raise RuntimeError("kidney_fibers: no room to place the fibres; lower min_gap")
        step, turn, grow, sweeps = 0.5 * float(radii.mean()), 0.5, GROWTH, 0
        while scale < 1.0:
            if sweeps >= self.max_sweeps:
                raise RuntimeError(
                    f"kidney_fibers: the packing jammed at {p * scale**2:.3f} after {sweeps} "
                    "sweeps; lower the volume fraction or the gap, or raise max_sweeps"
                )
            moves = rng.random((n, 3))
            kept = K.shake(x, phi, head, scale, gap, arc, box, cells, step, turn, moves)
            sweeps += 1
            factor = 1.1 if kept > 0.4 * n else 0.9
            step = min(max(step * factor, 1e-6 * float(radii.mean())), 0.25 * float(box.min()))
            turn = min(max(turn * factor, 1e-6), math.pi)
            trial = min(1.0, scale * (1.0 + grow))
            if K.fits(x, phi, head, trial, gap, arc, box, cells):
                scale, grow = trial, min(1.5 * grow, GROWTH)
            else:
                grow *= 0.5
        for _ in range(20):  # the memory of the growth shaken off
            K.shake(x, phi, head, 1.0, gap, arc, box, cells, step, turn, rng.random((n, 3)))
        back = np.empty(n, dtype=np.int64)
        back[order] = np.arange(n)
        return x[back], phi[back] % (2.0 * math.pi), sweeps

    def generate(self, domain: Domain, seed: SeedLike = None) -> S.ShapeStructure:
        from morphogen.kernels import kidneys as K

        rng, seed_info = make_rng(seed)
        plane = list(plane_axes(self.axis))
        box = np.asarray(domain.lengths, dtype=float)[plane]
        s = self.section()
        if not domain.periodic:
            box = box + 2.0 * s["reach"] * self.radius.upper() + self.min_gap
        radii = self._radii(rng, float(box[0] * box[1]))
        summary: dict = {"fibres": len(radii)}
        x, phi = np.zeros((0, 2)), np.zeros(0)
        if len(radii):
            x, phi, sweeps = self._pack(rng, radii, box)
            arc = np.array([s["curvature"], s["half_angle"], s["thickness"], s["centre"],
                            s["reach"]])  # fmt: skip
            summary.update(
                volume_fraction=math.pi * float(np.sum(radii**2)) / float(box[0] * box[1]),
                packing_sweeps=int(sweeps),
            )
            if len(radii) > 1:
                summary["smallest_gap"] = float(
                    K.smallest_gap(x, phi, radii, 1.0, arc, box, np.ones(2, dtype=np.int64))
                )
        centres = x - (s["centre"] * radii)[:, None] * np.column_stack([np.cos(phi), np.sin(phi)])
        table = S.ShapeTable.of(2, box, [
            S.arc(c, s["curvature"] * r, a, s["half_angle"], s["thickness"] * r)
            for c, a, r in zip(centres, phi, radii, strict=True)
        ])  # fmt: skip
        out = S.ShapeStructure(domain, table, axis=self.axis, model=self, seed=seed_info)
        out.metadata["summary"] = summary
        return out

    # -- theory --------------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float | None:
        """Mean number of fibres crossing a section of the domain normal to the axis."""
        area = float(np.prod(np.asarray(domain.lengths, dtype=float)[list(plane_axes(self.axis))]))
        if self.number is not None:
            return float(self.number) if domain.periodic else None
        return self.volume_fraction * area / (math.pi * self.radius.moment(2))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction ``p``, the number of fibres per unit area of a section,
        ``p / E[A]`` with ``E[A] = pi E[r^2]``, and the specific surface ``p E[P] / E[A]``: that
        of round fibres times the perimeter of the section over that of the disc of its area,
        given as ``roundness`` (its inverse)."""
        s = self.section()
        r1, r2 = self.radius.moment(1), self.radius.moment(2)
        if self.volume_fraction is not None:
            p = self.volume_fraction
        elif domain is not None and domain.periodic:
            area = np.prod(np.asarray(domain.lengths, dtype=float)[list(plane_axes(self.axis))])
            p = self.number * math.pi * r2 / float(area)
        else:
            return {}
        return {
            "volume_fraction": p,
            "intensity": p / (math.pi * r2),
            "specific_surface": p * s["perimeter"] * r1 / (math.pi * r2),
            "roundness": 2.0 * math.pi / s["perimeter"],
        }
