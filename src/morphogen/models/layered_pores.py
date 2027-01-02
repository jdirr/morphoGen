"""Flat pores that lie otherwise from the bottom to the top of each layer, as in the filaments of
a printed concrete.

A nozzle draws the air bubbles of a mortar along the filament. Once laid, the filament sags: its
bottom and its top spread sideways under the weight above, its middle does not, and each part
keeps pores of its own size and direction. Zhang et al. (2027) scanned it by tomography: pores
flattened along the vertical, finer and more often along the filament in the middle half of each
layer, coarser and more often across it in the bottom 35 % and the top 15 %.

**The model** (:class:`LayeredPores`). Layers of one height are stacked along an axis, and each is
cut into the same ``zones``, from its bottom up. A pore is an ellipsoid of relative semi-axes
``(a, b, c)``. Its first semi-axis follows the orientation law of its zone; its last lies as
close to the axis of the layers as the first lets it, so that a pore in the plane of the layers is
flat in it. A zone has its porosity, its law of equivalent diameters, its proportions and its
orientation law, those of the model where it gives none. The pores are laid by random sequential
addition, the largest first, each with its centre anywhere in its zone, no two closer than
``gap``: a pore whose centre is close to the boundary of its zone or of its layer crosses it.

In a zone of porosity ``φ`` the number of pores per unit volume is ``φ / (π <d³> / 6)``, and the
area of their surfaces ``φ S / V``, with ``S`` and ``V`` the mean area and volume of a pore. As
the pores do not overlap, the porosity of the whole is the mean of those of the zones, weighted by
their heights. The law :class:`~morphogen.orientations.PlanarVonMises` takes the order that
:func:`morphogen.morphology.profiles.orientation_profile` measures on a scan.

Reference: C. Zhang, M. Li, X. Zhu, Y. Zhang, Y. Zhang, H. Ye, W. Li, K. Wang, D.C.W. Tsang,
Governing role of layered pore orientation induced by the extrusion-deposition process in
mechanical anisotropy of 3D printed concrete, *Cem. Concr. Res.* 213 (2027) 108512,
doi:10.1016/j.cemconres.2026.108512.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.distributions import Constant, Distribution, distribution_from_config
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register
from morphogen.models.particles import Bodies, ParticleStructure, ellipsoid_area, random_addition
from morphogen.orientations import OrientationDistribution, Planar, orientation_from_config
from morphogen.seeding import SeedLike, make_rng

_ZONE_KEYS = ("height", "porosity", "diameter", "axes", "orientation")


@dataclass(frozen=True)
class PoreZone:
    """A zone of the layers of :class:`LayeredPores`: where it begins and ends (``low``,
    ``high``, parts of the height of a layer), its ``porosity``, the law of the equivalent
    ``diameter`` of its pores, their relative semi-``axes`` and the ``orientation`` of the
    first."""

    low: float
    high: float
    porosity: float
    diameter: Distribution
    axes: tuple[float, float, float]
    orientation: OrientationDistribution

    @property
    def height(self) -> float:
        return self.high - self.low

    def semi_axes(self, diameters) -> np.ndarray:
        """The semi-axes of pores of equivalent ``diameters``."""
        a = np.asarray(self.axes, dtype=float)
        d = np.asarray(diameters, dtype=float).reshape(-1, 1)
        return 0.5 * d * a / np.cbrt(np.prod(a))

    @property
    def number_density(self) -> float:
        """The number of pores per unit volume of the zone."""
        return self.porosity / (math.pi * self.diameter.moment(3) / 6.0)

    @property
    def surface(self) -> float:
        """The area of the pores per unit volume of the zone."""
        unit = float(ellipsoid_area(*self.semi_axes(1.0)[0]))
        return self.number_density * unit * self.diameter.moment(2)


def flat_axes(directions, normal, rng) -> np.ndarray:
    """Rotations whose first axis is each of the ``directions`` and whose third lies as close to
    ``normal`` as that lets it (at random about a direction along the normal)."""
    u = np.asarray(directions, dtype=float).reshape(-1, 3)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    n = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    w = n - (u @ n)[:, None] * u
    size = np.linalg.norm(w, axis=1)
    lost = size < 1e-9
    if lost.any():
        other = rng.normal(size=(int(lost.sum()), 3))
        other -= np.sum(other * u[lost], axis=1, keepdims=True) * u[lost]
        w[lost], size[lost] = other, np.linalg.norm(other, axis=1)
    w /= size[:, None]
    return np.stack([u, np.cross(w, u), w], axis=2)


@register
@dataclass(frozen=True)
class LayeredPores(Model):
    """Flat pores whose size and direction change through each layer (see
    :mod:`morphogen.models.layered_pores`): ellipsoids laid without overlap in zones that repeat
    from layer to layer, each zone with its porosity, its law of diameters, its proportions and
    its law of directions, as in the filaments of a printed concrete."""

    name = "layered_pores"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "matrix"}
    count_label = "pores"

    layer_height: float = param(10.0, doc="The height of a layer", unit="length")
    porosity: float = param(0.02, doc="The volume fraction of the pores", kind="fraction")
    diameter: Distribution = param(
        Constant(1.0),
        doc="The equivalent diameter of the pores (that of the sphere of the same volume): a "
        "number or a law",
        kind="distribution",
        unit="length",
    )
    axes: tuple[float, ...] = param(
        (2.0, 1.0, 0.6),
        doc="The relative semi-axes of a pore: along its direction, across it, and the one closest "
        "to the axis of the layers",
        kind="floats",
    )
    orientation: OrientationDistribution | None = param(
        None,
        doc="The law of the first semi-axis (default: any direction in the plane of the layers), "
        "e.g. {type: planar_von_mises, direction: [1, 0, 0], order: 0.3}",
        kind="orientation",
    )
    zones: tuple = param(
        (),
        doc="The zones of a layer, from its bottom up: mappings of height (parts of the layer, "
        "whatever their sum) and of what differs there from the model: porosity, diameter, axes, "
        "orientation (default: one zone)",
        kind="json",
    )
    axis: int = param(2, doc="The axis across the layers (0, 1 or 2)", kind="int")
    gap: float = param(0.0, doc="The smallest distance between two pores", unit="length")
    max_attempts: int | None = param(
        None, doc="The largest number of trials (default 10000 per pore)", kind="int"
    )

    def _validate(self) -> None:
        check_positive(self.layer_height, "layer_height")
        check_positive(self.gap, "gap", allow_zero=True)
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: positive")
        self.layer_zones()

    # -- the zones --------------------------------------------------------------------

    @property
    def normal(self) -> np.ndarray:
        """The unit vector across the layers."""
        return np.eye(3)[self.axis]

    def layer_zones(self) -> list[PoreZone]:
        """The zones of a layer, from its bottom up (:class:`PoreZone`)."""
        given = self.zones if isinstance(self.zones, (tuple, list)) else None
        if given is None or any(not isinstance(z, dict) for z in given):
            raise ValueError("zones: a list of mappings")
        given = given or ({},)
        heights = []
        for z in given:
            unknown = sorted(set(z) - set(_ZONE_KEYS))
            if unknown:
                raise ValueError(f"zones: unknown {unknown}; a zone has {', '.join(_ZONE_KEYS)}")
            heights.append(float(z.get("height", 1.0)))
            check_positive(heights[-1], "zones: height")
        ends = np.concatenate([[0.0], np.cumsum(heights)]) / sum(heights)
        ends[-1] = 1.0
        out = []
        for k, z in enumerate(given):
            porosity = float(z.get("porosity", self.porosity))
            if not 0.0 <= porosity < 1.0:
                raise ValueError(f"porosity: from 0 to 1, got {porosity!r}")
            axes = tuple(float(a) for a in np.atleast_1d(z.get("axes", self.axes)))
            if len(axes) != 3 or not all(a > 0 and math.isfinite(a) for a in axes):
                raise ValueError(f"axes: three positive numbers, got {axes}")
            law = z.get("orientation", self.orientation)
            law = (
                Planar(tuple(self.normal))
                if law is None
                else orientation_from_config(law, "zones: orientation")
            )
            diameter = distribution_from_config(z.get("diameter", self.diameter), "zones: diameter")
            out.append(PoreZone(float(ends[k]), float(ends[k + 1]), porosity, diameter, axes, law))
        if not any(z.porosity > 0 for z in out):
            raise ValueError("porosity: positive in one zone at least")
        return out

    def zone_of(self, heights) -> np.ndarray:
        """The index of the zone at each of the ``heights`` above the bottom of the first
        layer."""
        part = np.mod(np.asarray(heights, dtype=float) / self.layer_height, 1.0)
        ends = [z.high for z in self.layer_zones()]
        return np.minimum(np.searchsorted(ends, part, side="right"), len(ends) - 1)

    def mean_porosity(self) -> float:
        """The porosity of a whole number of layers."""
        return sum(z.height * z.porosity for z in self.layer_zones())

    def expected_count(self, domain: Domain) -> float:
        zones = self.layer_zones()
        return domain.volume * sum(z.height * z.number_density for z in zones)

    # -- realizations -----------------------------------------------------------------

    def _spans(self, zone: PoreZone, low: float, high: float) -> np.ndarray:
        """The heights of a zone between ``low`` and ``high``: a row (bottom, top) for each
        layer."""
        h = self.layer_height
        k = np.arange(math.floor(low / h) - 1, math.ceil(high / h) + 1)
        spans = np.stack([(k + zone.low) * h, (k + zone.high) * h], axis=1)
        spans = np.clip(spans, low, high)
        return spans[spans[:, 1] - spans[:, 0] > 1e-12 * h]

    @staticmethod
    def _diameters(rng, zone: PoreZone, volume: float) -> np.ndarray:
        """Diameters drawn until their pores fill the porosity of a ``volume`` of the zone."""
        target = zone.porosity * volume
        mean = math.pi * zone.diameter.moment(3) / 6.0
        d = np.empty(0)
        if target <= 0:
            return d
        while True:
            d = np.concatenate([d, zone.diameter.sample(rng, int(1.1 * target / mean) + 16)])
            filled = np.cumsum(math.pi * d**3 / 6.0)
            if filled[-1] >= target:
                break
        k = int(np.searchsorted(filled, target))
        before = filled[k - 1] if k else 0.0
        return d[: k + 1 if filled[k] - target <= target - before else k]

    def generate(self, domain: Domain, seed: SeedLike = None) -> ParticleStructure:
        rng, seed_info = make_rng(seed)
        zones = self.layer_zones()
        largest = max(
            float(z.semi_axes(float(z.diameter.upper())).max()) for z in zones if z.porosity > 0
        )
        if domain.periodic:
            layers = domain.lengths[self.axis] / self.layer_height
            if abs(layers - round(layers)) > 1e-6 * layers or round(layers) < 1:
                raise ValueError(
                    f"layered_pores: a periodic box must be a whole number of layers high "
                    f"({domain.lengths[self.axis]:g} for layers of {self.layer_height:g})"
                )
            around = domain
        else:  # the pores whose centres lie out of the box and that enter it
            around = domain.dilated(largest + self.gap)
        box = np.asarray(around.lengths, dtype=float)
        if np.any(box < 4.0 * largest + 2.0 * self.gap):
            raise ValueError(
                "layered_pores: the pores are too large for the box: each side must span twice "
                "the largest (and the gap)"
            )
        # heights from the bottom of the first layer, that of the box
        low = float(around.lower[self.axis] - domain.lower[self.axis])
        across = float(np.prod(box)) / box[self.axis]
        spans, sizes, turns, home = [], [], [], []
        for k, zone in enumerate(zones):
            spans.append(self._spans(zone, low, low + box[self.axis]))
            volume = across * float(np.sum(spans[k][:, 1] - spans[k][:, 0]))
            d = self._diameters(rng, zone, volume)
            sizes.append(zone.semi_axes(d))
            u = np.asarray(zone.orientation.sample(rng, len(d)), dtype=float).reshape(-1, 3)
            turns.append(flat_axes(u, self.normal, rng))
            home.append(np.full(len(d), k))
        semi, home = np.concatenate(sizes), np.concatenate(home)
        n = len(semi)
        bodies = Bodies.single(
            np.zeros((n, 3)),
            np.concatenate(turns),
            np.zeros(n),
            K.ELLIPSOID,
            np.concatenate([semi, np.zeros((n, 1))], axis=1),
        )
        if n:

            def in_zone(rng, body, k):
                """Centres anywhere in the zone of a pore."""
                rows = spans[home[body]]
                reach = np.cumsum(rows[:, 1] - rows[:, 0])
                at = rng.random(k) * reach[-1]
                row = np.minimum(np.searchsorted(reach, at, side="right"), len(rows) - 1)
                points = rng.random((k, 3)) * box
                points[:, self.axis] = rows[row, 1] - (reach[row] - at) - low
                return points

            attempts = self.max_attempts or 10_000 * n
            centres = random_addition(
                bodies, box, periodic=True, gap=self.gap, rng=rng, max_attempts=attempts,
                candidates=in_zone,
            )  # fmt: skip
            bodies.centers = around.lower + centres
        if not domain.periodic:
            keep = domain.distance_to_box(bodies.centers) <= bodies.body_radii()
            bodies, home = bodies.subset(keep), home[keep]
        out = ParticleStructure(domain, bodies, 1, model=self, seed=seed_info)
        summary: dict = {"n_pores": len(bodies)}
        if domain.periodic:
            summary["porosity"] = out.volume_fraction()
        for k in range(len(zones)):
            summary[f"n_pores_zone_{k + 1}"] = int(np.count_nonzero(home == k))
        out.metadata["summary"] = summary
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The porosity, the number of pores and their area per unit volume of a whole number of
        layers, and the porosity of each zone."""
        zones = self.layer_zones()
        out = {
            "volume_fraction": 1.0 - self.mean_porosity(),
            "porosity": self.mean_porosity(),
            "number_density": sum(z.height * z.number_density for z in zones),
            "specific_surface": sum(z.height * z.surface for z in zones),
        }
        for k, z in enumerate(zones):
            out[f"porosity_zone_{k + 1}"] = z.porosity
        return out


__all__ = ["LayeredPores", "PoreZone", "flat_axes"]
