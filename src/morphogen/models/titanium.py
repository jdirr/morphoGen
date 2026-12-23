"""Microstructures of titanium alloys: α (hexagonal) and β (body-centred cubic) in the grains of
the prior β (:mod:`morphogen.models.transformed`), the α of the transformed β in the variants of
the relationship of Burgers (``{110}β ∥ (0001)α``, ``<-1-11>β ∥ <11-20>α``, 12 variants).

The prior β grains are the cells of a Laguerre tessellation of packed spheres of a law of
equivalent diameters (``grain_size``), of random crystals or of a texture. The
``microstructure``:

* ``lamellar`` (fully lamellar, colony): colonies (``colony_size``) of parallel α lamellae of
  one Burgers variant each, ``alpha_thickness`` thick, separated by ribs of retained β
  ``beta_thickness`` thick (the period their sum, the β of the parent orientation), on the
  {110} of the β parallel to the basal plane of the variant (or the family ``habit``), and a
  layer of grain-boundary α (``boundary_alpha``) along the prior β boundaries;
* ``basketweave`` (Widmanstätten basketweave): the same with colonies of a few lamellae (at
  most six periods across), so that the variants interweave;
* ``bimodal`` (duplex): primary α grains (``primary_fraction`` of the volume, random
  orientations) among grains of transformed β, lamellar;
* ``equiaxed``: α grains with intergranular β (``boundary_beta``: the thickness of its layer
  along the boundaries);
* ``martensite``: α' martensite, plates of the Burgers variants in packets of their {110}
  planes (``packet_size``), ``alpha_thickness`` wide;
* ``beta``: a β-annealed grain of β (metastable β alloys).

The phases: 1 α, 2 β, 3 α' martensite; every label has its crystal (the hexagonal α of the axis
c along its third axis).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import (
    Constant,
    Discrete,
    Distribution,
    LogNormal,
    TruncatedNormal,
    Uniform,
    _Shifted,
)
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.transformed import Constituent, TransformedStructure, build, parent_grains
from morphogen.orientations import OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

MICROSTRUCTURES = ("lamellar", "basketweave", "bimodal", "equiaxed", "martensite", "beta")
ALPHA, BETA, MARTENSITE = 1, 2, 3


@register
@dataclass(frozen=True)
class Titanium(Model):
    """Microstructures of titanium alloys (see :mod:`morphogen.models.titanium`): lamellar
    colonies and basketweave of the Burgers variants of the prior β grains, bimodal (primary
    α in transformed β), equiaxed (α with intergranular β), α' martensite, β."""

    name = "titanium"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {ALPHA: "alpha", BETA: "beta", MARTENSITE: "alpha prime"}
    has_level_set: ClassVar[bool] = False
    count_label = "prior grains"
    oriented: ClassVar[bool] = True

    microstructure: str = param(
        "lamellar",
        doc="lamellar, basketweave, bimodal, equiaxed, martensite or beta",
        kind="str",
    )
    grain_size: Distribution = param(
        Constant(200.0),
        doc="The equivalent diameter of the prior β grains (of the α grains when equiaxed)",
        kind="distribution",
        unit="length",
    )
    texture: OrientationDistribution | None = param(
        None, doc="The texture of the prior β grains (default uniform)", kind="orientation"
    )
    colony_size: float = param(
        50.0,
        doc="Lamellar: the size of the colonies (basketweave: the length of a lamella)",
        unit="length",
    )
    alpha_thickness: Distribution = param(
        Constant(2.0),
        doc="The thickness of the α lamellae (or α' plates)",
        kind="distribution",
        unit="length",
    )
    beta_thickness: float = param(
        0.3, doc="The thickness of the β ribs between the lamellae", unit="length"
    )
    habit: str | None = param(
        None,
        doc="The family of the habit plane of the lamellae, e.g. '{334}' (default: the {110} of "
        "the β parallel to the basal plane of each variant)",
        kind="str",
    )
    boundary_alpha: float = param(
        0.0,
        doc="The thickness of the grain-boundary α along the prior β boundaries",
        unit="length",
    )
    primary_fraction: float = param(
        0.4, doc="Bimodal: the volume fraction of the primary α grains", kind="fraction"
    )
    boundary_beta: float = param(
        0.5, doc="Equiaxed: the thickness of the intergranular β", unit="length"
    )
    packet_size: float = param(30.0, doc="Martensite: the size of the packets", unit="length")

    def _validate(self) -> None:
        if self.microstructure not in MICROSTRUCTURES:
            raise ValueError(
                f"microstructure: one of {', '.join(MICROSTRUCTURES)}, got {self.microstructure!r}"
            )
        for name in ("colony_size", "packet_size"):
            check_positive(getattr(self, name), name)
        for name in ("beta_thickness", "boundary_alpha", "boundary_beta"):
            check_positive(getattr(self, name), name, allow_zero=True)
        check_fraction(self.primary_fraction, "primary_fraction")
        if self.habit is not None:
            from morphogen.models.particles import family_directions

            family_directions(self.habit, "habit")

    def constituents(self) -> list[Constituent]:
        kind = self.microstructure
        spacing = _shifted(self.alpha_thickness, self.beta_thickness)
        beta = self.beta_thickness / spacing.mean()
        lamellar = {
            "kind": "lamellar",
            "phase": ALPHA,
            "second_phase": BETA,
            "orientation": "Burgers",
            "spacing": spacing,
            "second_fraction": beta,
            "habit": self.habit,
            "boundary_thickness": self.boundary_alpha,
            "boundary_phase": ALPHA,
            "boundary_orientation": "Burgers",
        }
        if kind == "lamellar":
            return [Constituent("transformed beta", colony_size=self.colony_size, **lamellar)]
        if kind == "basketweave":  # colonies of a few lamellae: the variants interweave
            size = min(self.colony_size, 6.0 * spacing.mean())
            return [Constituent("transformed beta", colony_size=size, **lamellar)]
        if kind == "bimodal":
            return [
                Constituent("primary alpha", "grain", self.primary_fraction, phase=ALPHA),
                Constituent(
                    "transformed beta",
                    volume_fraction=1.0 - self.primary_fraction,
                    colony_size=self.colony_size,
                    **lamellar,
                ),
            ]
        if kind == "equiaxed":
            return [
                Constituent(
                    "alpha",
                    "grain",
                    1.0,
                    phase=ALPHA,
                    boundary_thickness=self.boundary_beta,
                    boundary_phase=BETA,
                    boundary_orientation="random",
                )
            ]
        if kind == "martensite":
            return [
                Constituent(
                    "alpha prime",
                    "laths",
                    1.0,
                    phase=MARTENSITE,
                    orientation="Burgers",
                    packet_size=self.packet_size,
                    block_width=Constant(1e9),
                    sub_block_width=None,
                    lath_width=self.alpha_thickness,
                    lath_spread=0.0,
                )
            ]
        return [Constituent("beta", "grain", 1.0, phase=BETA, orientation="parent")]

    def active_phases(self) -> dict[int, str]:
        kind = self.microstructure
        if kind == "martensite":
            return {MARTENSITE: "alpha prime"}
        if kind == "beta":
            return {BETA: "beta"}
        return {ALPHA: "alpha", BETA: "beta"}

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / (math.pi * self.grain_size.moment(3) / 6.0)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TransformedStructure:
        rng, seed_info = make_rng(seed)
        parents, g = parent_grains(domain, self.grain_size, rng, self.texture)
        out = build(domain, parents, g, self.constituents(), rng)
        out.model, out.seed = self, seed_info
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fraction of β in the lamellar colonies, the β ribs over the period of the
        lamellae, ``t_β / (E[t_α] + t_β)`` (the layers along the boundaries left out), and the
        fraction of α of the realization accordingly."""
        spacing = self.alpha_thickness.mean() + self.beta_thickness
        beta = self.beta_thickness / spacing
        out = {"lamellar_period": spacing, "beta_in_colonies": beta}
        kind = self.microstructure
        if kind in ("lamellar", "basketweave"):
            out["volume_fraction_beta"] = beta
        elif kind == "bimodal":
            out["volume_fraction_beta"] = (1.0 - self.primary_fraction) * beta
        if "volume_fraction_beta" in out:
            out["volume_fraction_alpha"] = 1.0 - out["volume_fraction_beta"]
        return out


def _shifted(law: Distribution, shift: float) -> Distribution:
    """The law of ``X + shift`` (the periods of the lamellae: an α lamella and a β rib), for
    five laws one of the same type."""
    if isinstance(law, Constant):
        return Constant(law.value + shift)
    if isinstance(law, Uniform):
        return Uniform(law.low + shift, law.high + shift)
    if isinstance(law, TruncatedNormal):
        return TruncatedNormal(law.loc + shift, law.scale, law.low + shift, law.high + shift)
    if isinstance(law, Discrete):
        return Discrete(tuple(v + shift for v in law.values), law.weights)
    if isinstance(law, LogNormal):  # a lognormal of the same mean and spread, shifted
        return LogNormal(law.mean_value + shift, law.std_value)
    return _Shifted(law, shift)
