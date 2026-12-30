"""Three-phase media by a Boolean random function of flat primary functions (Jeulin 2021,
§9.11.2, p. 293-296): the current collectors of electrochemical cells, a phase ``A1`` of
grains partly coated by a phase ``A2``, both in contact with pores ``A3``.

The Boolean random function ``Z(x) = ∨_k Z'(x - x_k)`` takes two values ``Z1 > Z2`` on its
primary functions, cylinders of three kinds implanted on independent Poisson points:

* cores: ``Z1`` on a ball of radius ``R1``, at the intensity ``θ1``;
* coated cores: ``Z1`` on a ball of radius ``R1``, ``Z2`` on the shell of thickness ``R2``
  about it, at ``θ2``;
* grains of the second phase: ``Z2`` on a ball of radius ``R3``, at ``θ3``.

Its thresholds are the phases: ``A1 = {Z >= Z1}`` (phase 1), ``A2 = {Z2 <= Z < Z1}`` (phase
2), the pores ``A3 = (A1 ∪ A2)^c`` (phase 0). ``A1`` is a Boolean model of the balls ``R1``
at ``θ1 + θ2``, and ``A1 ∪ A2`` one of the balls ``R1`` (``θ1``), ``R1 + R2`` (``θ2``) and
``R3`` (``θ3``), so that every probability of two points follows from the volumes ``V`` of
the balls, their covariograms ``K`` and the lens ``L`` of a ball ``R1`` and a ball ``R1 +
R2`` (14.58): :meth:`ThreePhaseBoolean.bivariate`. The radii follow any laws.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.distributions import Distribution, _blocks, _size_quadrature
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.combination import Combined
from morphogen.models.multi_boolean import lens_volume
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng


def _ball(r):
    return 4.0 / 3.0 * math.pi * np.asarray(r, dtype=float) ** 3


@register
@dataclass(frozen=True)
class ThreePhaseBoolean(Model):
    """Three phases thresholded from a Boolean random function of cylinder primary functions
    of two levels (Jeulin 2021, §9.11.2): cores (phase 1) of radius ``R1``, alone or coated
    by a shell of thickness ``R2`` (phase 2), grains of phase 2 of radius ``R3``, the pores
    (phase 0) in between; their fractions, covariances and cross covariances in closed
    form."""

    name = "three_phase_boolean"
    phases: ClassVar[dict[int, str]] = {0: "pores (A3)", 1: "cores (A1)",
                                        2: "shells and grains (A2)"}  # fmt: skip
    count_label = "grains"

    core_radius: Distribution = param(1.0, doc="Radius R1 of the cores", kind="distribution",
                                      unit="length")  # fmt: skip
    shell_thickness: Distribution = param(
        0.4, doc="Thickness R2 of the shells about the coated cores", kind="distribution",
        unit="length",
    )  # fmt: skip
    grain_radius: Distribution = param(
        0.8, doc="Radius R3 of the grains of the second phase", kind="distribution",
        unit="length",
    )  # fmt: skip
    core_intensity: float = param(0.02, doc="θ1: cores alone per unit volume",
                                  unit="1/volume")  # fmt: skip
    coated_intensity: float = param(0.04, doc="θ2: coated cores per unit volume",
                                    unit="1/volume")  # fmt: skip
    grain_intensity: float = param(0.03, doc="θ3: grains of the second phase per unit volume",
                                   unit="1/volume")  # fmt: skip

    def _validate(self) -> None:
        for name in ("core_intensity", "coated_intensity", "grain_intensity"):
            check_positive(getattr(self, name), name, allow_zero=True)
        if self.core_intensity + self.coated_intensity + self.grain_intensity <= 0.0:
            raise ValueError("three_phase_boolean: give a positive intensity")

    # -- the moments of the balls ---------------------------------------------------------

    def _nodes(self, law: Distribution, n: int = 48):
        r, w = _size_quadrature(law, n)
        r, w = np.asarray(r, dtype=float), np.asarray(w, dtype=float)
        return r, w / w.sum()

    def _outer(self):
        """Nodes and weights of ``R1 + R2`` (independent laws), by blocks of core radii."""
        r1, w1 = self._nodes(self.core_radius, 24)
        r2, w2 = self._nodes(self.shell_thickness, 24)
        for s in _blocks(len(r1), len(r2)):
            yield (r1[s, None] + r2[None, :]).reshape(-1), (w1[s, None] * w2[None, :]).reshape(-1)

    def _mean_ball(self, nodes) -> float:
        r, w = nodes
        return float(np.sum(w * _ball(r)))

    def _mean_union(self, nodes, h) -> np.ndarray:
        """``E[2 V(R) - K_R(h)]``: the measure of the union of two balls ``h`` apart."""
        r, w = nodes
        h = np.asarray(h, dtype=float)
        return np.sum(w * (2.0 * _ball(r) - lens_volume(r, r, h[..., None])), axis=-1)

    def _mean_mixed(self, h) -> np.ndarray:
        """``E[V(R1) + V(R1 + R2) - L(R1, R1 + R2; h)]``: a core at ``x`` and a coated grain at
        ``x + h``."""
        r1, w1 = self._nodes(self.core_radius, 24)
        r2, w2 = self._nodes(self.shell_thickness, 24)
        h = np.asarray(h, dtype=float)
        out = 0.0
        for s in _blocks(len(r1), len(r2)):
            a = np.repeat(r1[s], len(r2))
            b = a + np.tile(r2, len(r1[s]))
            w = np.repeat(w1[s], len(r2)) * np.tile(w2, len(r1[s]))
            out = out + np.sum(w * (_ball(a) + _ball(b) - lens_volume(a, b, h[..., None])), axis=-1)
        return out

    # -- probabilities ----------------------------------------------------------------------

    def fractions(self) -> tuple[float, float, float]:
        """The fractions of the pores, of ``A1`` and of ``A2`` (p. 295): ``p1 = 1 - q1``, ``q1 =
        exp(-(θ1 + θ2) E V(R1))``, ``q3 = exp(-(θ1 E V(R1) + θ2 E V(R1 + R2) + θ3 E
        V(R3)))``, ``p2 = q1 - q3``."""
        v1 = self._mean_ball(self._nodes(self.core_radius))
        q1 = math.exp(-(self.core_intensity + self.coated_intensity) * v1)
        v3 = self._mean_ball(self._nodes(self.grain_radius))
        q3 = math.exp(-(self.core_intensity * v1
                        + self.coated_intensity * sum(map(self._mean_ball, self._outer()))
                        + self.grain_intensity * v3))  # fmt: skip
        return q3, 1.0 - q1, q1 - q3

    def bivariate(self, h) -> np.ndarray:
        """``P(x ∈ phase i, x + h ∈ phase j)`` (3 x 3, phases 0, 1, 2) from three probabilities
        of two points outside the Boolean models: ``Q1(h)`` (both outside ``A1``), ``Q3(h)``
        (both in the pores) and ``M(h)`` (``x`` outside ``A1``, ``x + h`` in the pores), whose
        exponents are measures of unions of balls (p. 295; ``M`` is the book's ``C23 + C33``,
        whose exponent the book writes without its factor ``4π/3``)."""
        th1, th2, th3 = self.core_intensity, self.coated_intensity, self.grain_intensity
        n1, n3 = self._nodes(self.core_radius), self._nodes(self.grain_radius)
        q0, p1, p2 = self.fractions()
        q1 = 1.0 - p1
        Q1 = math.exp(-(th1 + th2) * float(self._mean_union(n1, h)))
        Q3 = math.exp(-(th1 * float(self._mean_union(n1, h))
                        + th2 * sum(float(self._mean_union(n, h)) for n in self._outer())
                        + th3 * float(self._mean_union(n3, h))))  # fmt: skip
        M = math.exp(-(th1 * float(self._mean_union(n1, h)) + th2 * float(self._mean_mixed(h))
                       + th3 * self._mean_ball(n3)))  # fmt: skip
        out = np.empty((3, 3))
        out[0, 0] = Q3
        out[0, 2] = out[2, 0] = M - Q3
        out[0, 1] = out[1, 0] = q0 - M
        out[1, 1] = 1.0 - 2.0 * q1 + Q1
        out[2, 2] = Q1 - 2.0 * M + Q3
        out[1, 2] = out[2, 1] = p2 - (Q1 - M)
        return out

    def covariance(self, h, phase: int = 1) -> float:
        """``P(x, x + h in the phase)``."""
        return float(self.bivariate(h)[int(phase), int(phase)])

    def lineal_path(self, length: float, phase: int = 0) -> float:
        """``P(l ⊂ A1^c)`` (phase 1: a segment missing the cores) or ``P(l ⊂ A3)`` (phase 0: in
        the pores), exponentials in ``l`` as for any Boolean model of convex grains (p. 296):
        ``exp(-Σ θ E[V(R) + π R^2 l])``."""

        def part(nodes):
            r, w = nodes
            return float(np.sum(w * (_ball(r) + math.pi * r * r * float(length))))

        th1, th2, th3 = self.core_intensity, self.coated_intensity, self.grain_intensity
        if int(phase) == 1:
            return math.exp(-(th1 + th2) * part(self._nodes(self.core_radius)))
        if int(phase) == 0:
            return math.exp(-(th1 * part(self._nodes(self.core_radius))
                              + th2 * sum(map(part, self._outer()))
                              + th3 * part(self._nodes(self.grain_radius))))  # fmt: skip
        raise ValueError("lineal_path: phase 0 (pores) or 1 (outside the cores)")

    # -- realizations ---------------------------------------------------------------------

    def _extent(self) -> float:
        return max(float(self.core_radius.upper()) + float(self.shell_thickness.upper()),
                   float(self.grain_radius.upper()))  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> Combined:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        extent = self._extent()
        if domain.periodic:
            if 2.0 * extent >= min(domain.size):
                edge = min(domain.size)
                raise ValueError(f"{self.name}: grains (radius {extent:g}) must be smaller "
                                 f"than half the periodic box (edge {edge:g})")  # fmt: skip
            window = domain
        else:
            window = domain.dilated(extent)

        def germs(theta):
            n = int(rng.poisson(theta * window.volume))
            return window.lower + rng.random((n, 3)) * window.lengths

        c1, c2, c3 = (
            germs(self.core_intensity),
            germs(self.coated_intensity),
            germs(self.grain_intensity),
        )
        r1 = self.core_radius.sample(rng, len(c1))
        r2 = self.core_radius.sample(rng, len(c2))
        shell = self.shell_thickness.sample(rng, len(c2))
        r3 = self.grain_radius.sample(rng, len(c3))

        def union(centres, radii):
            balls = Spheres(centres, radii)
            if not domain.periodic and len(centres):
                balls = balls.subset(domain.distance_to_box(centres) <= radii)
            return PrimitiveUnion(domain, spheres=balls)

        cores = union(np.vstack([c1, c2]), np.concatenate([r1, r2]))
        outer = union(np.vstack([c1, c2, c3]), np.concatenate([r1, r2 + shell, r3]))
        # the cores cover the shells and grains, which cover the pores
        return Combined(domain, "inclusions", [PrimitiveUnion(domain), outer, cores], [2, 1],
                        model=self, seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return (self.core_intensity + self.coated_intensity + self.grain_intensity) * domain.volume

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        q0, p1, p2 = self.fractions()
        s1 = (self.core_intensity + self.coated_intensity) * (1.0 - p1) * float(
            np.sum(self._nodes(self.core_radius)[1] * 4.0 * math.pi
                   * self._nodes(self.core_radius)[0] ** 2))  # fmt: skip
        return {"phase_fraction_0": q0, "phase_fraction_1": p1, "phase_fraction_2": p2,
                "specific_surface_1": s1}  # fmt: skip
