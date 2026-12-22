"""Spheres on the germs of interacting or varying point processes (Jeulin 2021, §5.4–5.8,
§6.12): ``germ_grain``, and the germs that :class:`~morphogen.models.tessellation.Voronoi`
takes from the same processes (the Cox–Voronoi tessellation of §7.4.1, Fig. 7.2).

The germs (:mod:`morphogen.kernels.point_processes`):

* ``poisson``: the Boolean model of spheres;
* ``strauss``: a Strauss process of interaction ``γ`` within ``interaction_radius`` (``γ =
  0``: the hard-core Gibbs process), its activity set by the Poisson–saddlepoint
  approximation so that its intensity is near ``intensity``;
* ``multiscale``: the multiscale Strauss process, a pair potential constant by steps (the
  factor ``interactions[k]`` for each pair at a distance in ``[interaction_radii[k-1],
  interaction_radii[k])``; a hard core when the first is 0), and ``soft_core``: the soft core
  ``(σ/r)^{2/κ}`` of Ogata & Tanemura (σ the ``interaction_radius``, κ the ``softness``), both
  of their activity set by the same approximation (Jeulin's general pair potentials, §5.7);
* ``saturation``: Geyer's saturation process, ``γ^{min(s, t_i)}`` for each point of ``t_i``
  neighbours within ``interaction_radius``: clustered for ``γ > 1``, repulsive for ``γ < 1``;
  its ``intensity`` is the activity ``β`` (no approximation of its intensity holds when it
  clusters);
* ``determinantal``: a determinantal process of intensity ``ρ`` and pair correlation ``1 -
  (C(r)/ρ)²`` exactly, of the Gaussian kernel ``ρ exp(-|h|²/α²)``, the Whittle–Matérn or the
  Cauchy kernel of shape ``ν`` (``kernel``, ``kernel_shape``; Lavancier, Møller & Rubak 2015);
  ``range`` the fraction of the largest range of the kernel;
* ``gradient``: Poisson points of the intensity ``θ (1 + g (z - z_c) / H)`` varying along
  ``z`` (``g`` in ``[-1, 1]``, ``H`` the half height of the domain);
* ``cox``: Poisson points of intensity ``θ`` in the phase 1 of the ``directing`` model and
  ``θ × outside_ratio`` outside it (a Cox process directed by a random set).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.kernels import point_processes as pp
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Spheres
from morphogen.seeding import SeedLike, make_rng

#: The point processes of the germs
GERMS = (
    "poisson",
    "strauss",
    "multiscale",
    "soft_core",
    "saturation",
    "determinantal",
    "gradient",
    "cox",
)


def process_germs(kind: str, rng: np.random.Generator, window: Domain, theta: float, *,
                  interaction_radius: float = 1.0, interaction: float = 0.5,
                  dpp_range: float = 0.9, gradient: float = 0.0, directing=None,
                  outside_ratio: float = 0.0, seed=None, span=None, interaction_radii=None,
                  interactions=None, softness: float = 0.5, saturation: int = 1,
                  kernel: str = "gaussian", kernel_shape: float = 1.0) -> np.ndarray:  # fmt: skip
    """The germs of a point process of mean intensity ``theta`` in a window (a box; a
    periodic window wraps the interactions), as (n, 3) points; ``span``: the extent along
    ``z`` of the domain whose middle and half height set a gradient (default: the
    window's)."""
    lower, upper = window.lower, window.upper
    if kind == "poisson":
        n = int(rng.poisson(theta * window.volume))
        return lower + rng.random((n, 3)) * window.lengths
    if kind == "strauss":
        beta = pp.strauss_beta(theta, interaction, interaction_radius)
        return pp.strauss(rng, lower, upper, beta, interaction, interaction_radius,
                          periodic=window.periodic)  # fmt: skip
    if kind == "multiscale":
        g = pp.steps_integral(interaction_radii, interactions)
        return pp.gibbs(rng, lower, upper, pp.saddlepoint_beta(theta, g), potential="steps",
                        radii=interaction_radii, gammas=interactions,
                        periodic=window.periodic)  # fmt: skip
    if kind == "soft_core":
        g = pp.soft_core_integral(interaction_radius, softness)
        return pp.gibbs(rng, lower, upper, pp.saddlepoint_beta(theta, g), potential="soft_core",
                        sigma=interaction_radius, kappa=softness,
                        periodic=window.periodic)  # fmt: skip
    if kind == "saturation":
        return pp.saturation(rng, lower, upper, theta, interaction, interaction_radius,
                             saturation, periodic=window.periodic)  # fmt: skip
    if kind == "determinantal":
        alpha = dpp_range * pp.kernel_max_range(theta, kernel, kernel_shape)
        return pp.determinantal(rng, lower, upper, theta, alpha, kernel=kernel, nu=kernel_shape)
    if kind == "gradient":  # relative to the domain (``span``), clipped at 0 beyond it
        lo, hi = span if span is not None else (lower[2], upper[2])
        centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)

        def rate(points):
            return theta * np.maximum(1.0 + gradient * (points[:, 2] - centre) / half, 0.0)

        reach = max(upper[2] - centre, centre - lower[2]) / half
        return pp.inhomogeneous_poisson(rng, lower, upper, rate,
                                        theta * (1.0 + abs(gradient) * reach))  # fmt: skip
    if kind == "cox":
        top = theta * max(1.0, outside_ratio)
        n = int(rng.poisson(top * window.volume))
        points = lower + rng.random((n, 3)) * window.lengths
        medium = directing.generate(window, seed)
        rate = np.where(medium.contains(points), theta, theta * outside_ratio)
        return points[rng.random(n) * top < rate]
    raise ValueError(f"germs: one of {', '.join(GERMS)}, got {kind!r}")


def check_process(kind: str, interaction_radius: float, interaction: float, dpp_range: float,
                  gradient: float, directing, outside_ratio: float, *, interaction_radii=None,
                  interactions=None, softness: float = 0.5, saturation: int = 1,
                  kernel: str = "gaussian", kernel_shape: float = 1.0) -> None:  # fmt: skip
    """The parameters of the germs of :func:`process_germs`."""
    if kind not in GERMS:
        raise ValueError(f"germs: one of {', '.join(GERMS)}, got {kind!r}")
    if kind == "strauss":
        check_positive(interaction_radius, "interaction_radius")
        if not 0.0 <= interaction <= 1.0:
            raise ValueError("interaction: γ in [0, 1] (0: hard core; 1: Poisson)")
    if kind == "multiscale":
        if interaction_radii is None or interactions is None:
            raise ValueError("germs multiscale: interaction_radii and interactions")
        r = np.asarray(interaction_radii, dtype=float)
        g = np.asarray(interactions, dtype=float)
        if r.shape != g.shape or r.size == 0 or np.any(np.diff(r) <= 0) or r[0] <= 0:
            raise ValueError("interaction_radii: positive and increasing, one per interaction")
        if np.any(g < 0) or np.any(g > 1) or np.any(g[1:] == 0.0):
            raise ValueError("interactions: each γ in [0, 1], a hard core (0) only first")
    if kind == "soft_core":
        check_positive(interaction_radius, "interaction_radius")
        if not 0.0 < softness < 2.0 / 3.0:
            raise ValueError("softness: κ in (0, 2/3) in space")
    if kind == "saturation":
        check_positive(interaction_radius, "interaction_radius")
        if interaction <= 0.0:
            raise ValueError("interaction: γ > 0 for the saturation process")
        if int(saturation) < 1:
            raise ValueError("saturation: at least 1")
    if kind == "determinantal":
        if kernel not in pp.KERNELS:
            raise ValueError(f"kernel: one of {', '.join(pp.KERNELS)}, got {kernel!r}")
        if kernel != "gaussian":
            check_positive(kernel_shape, "kernel_shape")
    if kind == "determinantal" and not 0.0 < dpp_range <= 1.0:
        raise ValueError("range: in (0, 1], the fraction of the largest range of the kernel")
    if kind == "gradient" and not -1.0 <= gradient <= 1.0:
        raise ValueError("gradient: in [-1, 1], so that the intensity stays non-negative")
    if kind == "cox":
        if directing is None:
            raise ValueError("germs cox: a directing model (its phase 1 holds the germs)")
        if outside_ratio < 0.0:
            raise ValueError("outside_ratio: non-negative")


@register
@dataclass(frozen=True)
class GermGrainSpheres(Model):
    """Spheres on the germs of a point process: Poisson (the Boolean model), Strauss or
    hard-core Gibbs, determinantal (Gaussian kernel), Poisson of an intensity varying along
    ``z``, or Cox in the phase of another model (Jeulin 2021, §5.4–5.8, §6.12; see
    :mod:`morphogen.models.germ_grain`)."""

    name = "germ_grain"
    family = "Point processes and Boolean models"
    phases: ClassVar[dict[int, str]] = {0: "matrix", 1: "spheres"}
    count_label = "spheres"

    radius: Distribution = param(
        Constant(0.5), doc="Sphere radius (number or distribution)", kind="distribution",
        unit="length",
    )  # fmt: skip
    intensity: float = param(1.0, doc="Mean number of germs per unit volume",
                             unit="1/length^3")  # fmt: skip
    germs: str = param("strauss", doc="Germs: " + ", ".join(GERMS), kind="str")
    interaction_radius: float = param(
        1.0, doc="Strauss germs: the distance of the interaction R", unit="length"
    )
    interaction: float = param(
        0.0, doc="Strauss germs: the factor γ of each pair closer than R (0: hard core; 1: "
        "Poisson); saturation germs: the factor γ of each neighbour, up to the saturation "
        "(above 1: clusters)", kind="float",
    )  # fmt: skip
    interaction_radii: tuple[float, ...] | None = param(
        None, doc="Multiscale germs: the radii of the steps of the pair potential, increasing",
        kind="floats", unit="length",
    )  # fmt: skip
    interactions: tuple[float, ...] | None = param(
        None, doc="Multiscale germs: the factor γ of each pair in each step (a hard core: 0 "
        "first)", kind="floats",
    )  # fmt: skip
    softness: float = param(
        0.5, doc="Soft-core germs: κ of the potential (σ/r)^(2/κ), in (0, 2/3) (σ: the "
        "interaction radius)",
    )  # fmt: skip
    saturation: int = param(
        2, doc="Saturation germs: the most neighbours counted for each point", kind="int"
    )
    kernel: str = param(
        "gaussian", doc="Determinantal germs: the kernel, gaussian, whittle_matern or cauchy",
        kind="str",
    )  # fmt: skip
    kernel_shape: float = param(
        1.0, doc="Determinantal germs: the shape ν of the Whittle–Matérn or Cauchy kernel"
    )
    dpp_range: float = param(
        0.9, doc="Determinantal germs: the range α of the kernel, as a fraction of its "
        "largest (1/(√π ρ^(1/3)) for the Gaussian)", kind="fraction",
    )  # fmt: skip
    gradient: float = param(
        0.0, doc="Gradient germs: the relative change of the intensity from the middle to the "
        "top of the domain (in [-1, 1])",
    )  # fmt: skip
    directing: Model | None = param(
        None, doc="Cox germs: the model whose phase 1 holds the germs", kind="model"
    )
    outside_ratio: float = param(
        0.0, doc="Cox germs: the intensity outside the directing phase, over that inside"
    )

    def _validate(self) -> None:
        check_positive(self.intensity, "intensity")
        check_process(self.germs, self.interaction_radius, self.interaction, self.dpp_range,
                      self.gradient, self.directing, self.outside_ratio,
                      **self._process_options())  # fmt: skip

    def _process_options(self) -> dict:
        """The options of the other processes of :func:`process_germs`."""
        return {"interaction_radii": self.interaction_radii, "interactions": self.interactions,
                "softness": self.softness, "saturation": self.saturation, "kernel": self.kernel,
                "kernel_shape": self.kernel_shape}  # fmt: skip

    def _reach(self) -> float:
        """The range of the interaction of the germs (0 for the others)."""
        if self.germs in ("strauss", "saturation"):
            return self.interaction_radius
        if self.germs == "multiscale":
            return float(max(self.interaction_radii))
        if self.germs == "soft_core":
            return pp.soft_core_cutoff(self.interaction_radius, self.softness)
        return 0.0

    @property
    def supports_periodic(self) -> bool:
        if self.germs == "gradient":
            return False
        if self.germs == "cox":
            return self.directing.supports_periodic
        return True

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        rmax = self.radius.upper()
        if domain.periodic:
            if 2.0 * rmax >= min(domain.size):
                raise ValueError(f"{self.name}: spheres too large for the periodic box")
            window = domain
        else:
            reach = rmax + self._reach()
            window = domain.dilated(reach + 2.0 * self.intensity ** (-1.0 / 3.0))
        child = int(rng.integers(2**31 - 1))
        centers = process_germs(
            self.germs, rng, window, self.intensity, interaction_radius=self.interaction_radius,
            interaction=self.interaction, dpp_range=self.dpp_range, gradient=self.gradient,
            directing=self.directing, outside_ratio=self.outside_ratio, seed=child,
            span=(domain.lower[2], domain.upper[2]), **self._process_options(),
        )  # fmt: skip
        radii = self.radius.sample(rng, len(centers))
        spheres = Spheres(centers, radii)
        if not domain.periodic:
            spheres = spheres.subset(domain.distance_to_box(centers) <= radii)
        return PrimitiveUnion(domain, spheres=spheres, model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float:
        """Mean number of germs in the domain (Strauss: by the saddlepoint approximation;
        Cox: of the germs inside the directing phase, at most)."""
        return self.intensity * domain.volume

    def pair_correlation(self, r) -> np.ndarray:
        """The pair correlation of the germs where it is known: 1 for Poisson germs,
        ``1 - exp(-2 r²/α²)`` for the determinantal ones; 0 within the hard core of the
        hard-core Gibbs process (and unknown beyond)."""
        r = np.asarray(r, dtype=float)
        if self.germs in ("poisson", "gradient"):
            return np.ones_like(r)
        if self.germs == "determinantal":
            return pp.kernel_pair_correlation(r, self.kernel_range(), self.kernel,
                                              self.kernel_shape)  # fmt: skip
        raise NotImplementedError(f"pair_correlation: no closed form for {self.germs} germs")

    def kernel_range(self) -> float:
        """The range ``α`` of the determinantal kernel."""
        return self.dpp_range * pp.kernel_max_range(self.intensity, self.kernel, self.kernel_shape)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        out = {"intensity": float(self.intensity)}
        mean_volume = 4.0 / 3.0 * math.pi * self.radius.moment(3)
        if self.germs == "poisson":
            q = math.exp(-self.intensity * mean_volume)
            out.update(volume_fraction=1.0 - q, specific_surface=self.intensity * q * 4.0
                       * math.pi * self.radius.moment(2))  # fmt: skip
        elif self.germs == "strauss":  # the intensity asked is the saddlepoint's
            out["activity"] = pp.strauss_beta(self.intensity, self.interaction,
                                              self.interaction_radius)  # fmt: skip
            out["intensity_is_approximate"] = 1.0
        elif self.germs == "multiscale":  # the intensity asked is the saddlepoint's
            g = pp.steps_integral(self.interaction_radii, self.interactions)
            out.update(activity=pp.saddlepoint_beta(self.intensity, g),
                       intensity_is_approximate=1.0)  # fmt: skip
        elif self.germs == "soft_core":
            g = pp.soft_core_integral(self.interaction_radius, self.softness)
            out.update(activity=pp.saddlepoint_beta(self.intensity, g),
                       intensity_is_approximate=1.0)  # fmt: skip
        elif self.germs == "saturation":  # no approximation of its intensity: the activity
            out = {"activity": float(self.intensity)}
        elif self.germs == "determinantal":
            top = pp.kernel_max_range(self.intensity, self.kernel, self.kernel_shape)
            out.update(kernel_range=self.kernel_range(), largest_range=top)
        return out | {"mean_grain_volume": mean_volume}


__all__ = ["GERMS", "GermGrainSpheres", "check_process", "process_germs"]
