"""Microstructures of steels: ferrite, pearlite, martensite, bainite and retained austenite in
the grains of the prior austenite (:mod:`morphogen.models.transformed`).

The prior austenite grains are the cells of a Laguerre tessellation of packed spheres of a law
of equivalent diameters (``grain_size``), of random crystals or of a texture; each takes one of
the constituents of ``fractions`` (by volume):

* ``ferrite``: a polygonal grain of ferrite of a random orientation;
* ``pearlite``: colonies (``colony_size``) of lamellae of ferrite and cementite, of an
  interlamellar spacing (``interlamellar_spacing``, a law per colony) and a fraction of
  cementite (``cementite_fraction``, 0.12 at the eutectoid: the lever rule between 0.02 and
  6.67 % of carbon), each colony of its own orientation of its lamellae;
* ``martensite``: lath martensite (Morito et al. 2003, 2006): packets (``packet_size``) on the
  four close-packed planes of the austenite, blocks of a ``block_width`` each of a pair of
  variants of the relationship (``KS``, Kurdjumov–Sachs, or ``NW``), sub-blocks of the two
  variants in turn (``sub_block_width``), laths (``lath_width``, scattered by ``lath_spread``
  degrees), and films of retained austenite between the laths (``film_thickness``);
* ``bainite``: sheaves (``sheaf_size``) of laths of bainitic ferrite (``lath_width``) of one
  variant each; ``upper``: films of cementite between the laths (``film_thickness``);
  ``lower``: platelets of cementite inside the laths, inclined to them by ``carbide_angle``
  (60°), of a ``carbide_spacing`` and ``carbide_thickness``;
* ``austenite``: a block of retained austenite (the crystal of the parent).

Grains of pearlite or of bainite may be lined with allotriomorphs of ferrite along the
boundaries of the prior grains (``allotriomorph_thickness``). The phases: 1 ferrite (polygonal,
pearlitic, allotriomorphs), 2 cementite, 3 martensite, 4 bainitic ferrite, 5 austenite; every
label has its crystal orientation (the variants of the relationship in their prior grain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from morphogen._utils import as_number, check_fraction, check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.transformed import Constituent, TransformedStructure, build, parent_grains
from morphogen.orientations import OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

CONSTITUENTS = ("ferrite", "pearlite", "martensite", "bainite", "austenite")
FERRITE, CEMENTITE, MARTENSITE, BAINITE, AUSTENITE = 1, 2, 3, 4, 5


@register
@dataclass(frozen=True)
class Steel(Model):
    """Microstructures of steels (see :mod:`morphogen.models.steel`): prior austenite grains
    of a law of sizes, each ferrite, pearlite, martensite, bainite or retained austenite in
    the given fractions, with their colonies, lamellae, packets, blocks, laths, films and
    carbides and the crystal of each unit."""

    name = "steel"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {
        FERRITE: "ferrite",
        CEMENTITE: "cementite",
        MARTENSITE: "martensite",
        BAINITE: "bainitic ferrite",
        AUSTENITE: "austenite",
    }
    has_level_set: ClassVar[bool] = False
    count_label = "prior grains"
    oriented: ClassVar[bool] = True

    grain_size: Distribution = param(
        Constant(20.0),
        doc="The equivalent diameter of the prior austenite grains (a number or a law)",
        kind="distribution",
        unit="length",
    )
    fractions: tuple = param(
        (("ferrite", 0.75), ("pearlite", 0.25)),
        doc="The volume fractions of the constituents: a mapping of ferrite, pearlite, "
        "martensite, bainite and austenite, e.g. {ferrite: 0.8, martensite: 0.2}",
        kind="json",
    )
    texture: OrientationDistribution | None = param(
        None,
        doc="The texture of the prior austenite grains (default uniform)",
        kind="orientation",
    )
    relationship: str = param(
        "KS", doc="KS (Kurdjumov-Sachs) or NW (Nishiyama-Wassermann)", kind="str"
    )
    colony_size: float = param(5.0, doc="Pearlite: the size of the colonies", unit="length")
    interlamellar_spacing: Distribution = param(
        Constant(0.25),
        doc="Pearlite: the interlamellar spacing (a law per colony)",
        kind="distribution",
        unit="length",
    )
    cementite_fraction: float = param(
        0.12, doc="Pearlite: the fraction of cementite", kind="fraction"
    )
    packet_size: float = param(8.0, doc="Martensite: the size of the packets", unit="length")
    block_width: Distribution = param(
        Constant(2.0),
        doc="Martensite: the width of the blocks",
        kind="distribution",
        unit="length",
    )
    sub_block_width: Distribution | None = param(
        Constant(1.0),
        doc="Martensite: the width of the sub-blocks (none: one variant per block)",
        kind="distribution",
        unit="length",
    )
    lath_width: Distribution | None = param(
        Constant(0.25),
        doc="Martensite and bainite: the width of the laths (none: no laths)",
        kind="distribution",
        unit="length",
    )
    lath_spread: float = param(1.0, doc="The scatter of the orientations of the laths (degrees)")
    film_thickness: float = param(
        0.0,
        doc="Films between the laths: retained austenite (martensite), cementite (upper bainite)",
        unit="length",
    )
    bainite: str = param("upper", doc="Bainite: upper or lower", kind="str")
    sheaf_size: float = param(6.0, doc="Bainite: the size of the sheaves", unit="length")
    carbide_spacing: float = param(
        0.3, doc="Lower bainite: the spacing of the carbides", unit="length"
    )
    carbide_thickness: float = param(
        0.03, doc="Lower bainite: the thickness of the carbides", unit="length"
    )
    carbide_angle: float = param(
        60.0, doc="Lower bainite: the angle of the carbides to the laths (degrees)"
    )
    allotriomorph_thickness: float = param(
        0.0,
        doc="Allotriomorphs of ferrite along the prior boundaries of the grains of "
        "pearlite and bainite (their thickness)",
        unit="length",
    )

    def _validate(self) -> None:
        self._fractions()
        if self.relationship not in ("KS", "NW"):
            raise ValueError("relationship: KS or NW")
        if self.bainite not in ("upper", "lower"):
            raise ValueError("bainite: upper or lower")
        check_fraction(self.cementite_fraction, "cementite_fraction")
        for name in ("colony_size", "packet_size", "sheaf_size"):
            check_positive(getattr(self, name), name)
        for name in ("film_thickness", "allotriomorph_thickness", "lath_spread"):
            check_positive(getattr(self, name), name, allow_zero=True)

    def _fractions(self) -> dict[str, float]:
        raw = self.fractions
        try:
            items = dict(raw).items()  # (a mapping, or its pairs)
        except (TypeError, ValueError):
            raise ValueError(f"fractions: a mapping of constituents, got {raw!r}") from None
        out = {}
        for name, value in items:
            if name not in CONSTITUENTS:
                raise ValueError(
                    f"fractions: constituents of {', '.join(CONSTITUENTS)}, got {name!r}"
                )
            out[str(name)] = as_number(value, f"fractions.{name}")
        if not out or any(v < 0 for v in out.values()) or abs(sum(out.values()) - 1.0) > 1e-6:
            raise ValueError("fractions: non-negative volume fractions summing to 1")
        return out

    def constituents(self) -> list[Constituent]:
        out = []
        layer = {
            "boundary_thickness": self.allotriomorph_thickness,
            "boundary_phase": FERRITE,
            "boundary_orientation": "random",
        }
        for name, f in self._fractions().items():
            if f <= 0:
                continue
            if name == "ferrite":
                out.append(Constituent(name, "grain", f, phase=FERRITE))
            elif name == "austenite":
                out.append(Constituent(name, "grain", f, phase=AUSTENITE, orientation="parent"))
            elif name == "pearlite":
                out.append(
                    Constituent(
                        name,
                        "lamellar",
                        f,
                        phase=FERRITE,
                        second_phase=CEMENTITE,
                        orientation="random",
                        colony_size=self.colony_size,
                        spacing=self.interlamellar_spacing,
                        second_fraction=self.cementite_fraction,
                        **layer,
                    )
                )
            elif name == "martensite":
                out.append(
                    Constituent(
                        name,
                        "laths",
                        f,
                        phase=MARTENSITE,
                        orientation=self.relationship,
                        packet_size=self.packet_size,
                        block_width=self.block_width,
                        sub_block_width=self.sub_block_width,
                        lath_width=self.lath_width,
                        lath_spread=self.lath_spread,
                        film_thickness=self.film_thickness,
                        film_phase=AUSTENITE,
                    )
                )
            else:  # bainite: sheaves of laths of one variant
                lower = self.bainite == "lower"
                out.append(
                    Constituent(
                        name,
                        "laths",
                        f,
                        phase=BAINITE,
                        orientation=self.relationship,
                        packet_size=self.sheaf_size,
                        block_width=Constant(1e9),
                        sub_block_width=None,
                        lath_width=self.lath_width,
                        lath_spread=self.lath_spread,
                        film_thickness=0.0 if lower else self.film_thickness,
                        film_phase=CEMENTITE,
                        carbide_spacing=self.carbide_spacing if lower else 0.0,
                        carbide_thickness=self.carbide_thickness if lower else 0.0,
                        carbide_angle=self.carbide_angle,
                        carbide_phase=CEMENTITE,
                        **layer,
                    )
                )
        return out

    def active_phases(self) -> dict[int, str]:
        f = self._fractions()
        out = {}
        if f.get("ferrite", 0) > 0 or self.allotriomorph_thickness > 0 or f.get("pearlite", 0) > 0:
            out[FERRITE] = "ferrite"
        if f.get("pearlite", 0) > 0 or (
            f.get("bainite", 0) > 0 and (self.bainite == "lower" or self.film_thickness > 0)
        ):
            out[CEMENTITE] = "cementite"
        if f.get("martensite", 0) > 0:
            out[MARTENSITE] = "martensite"
        if f.get("bainite", 0) > 0:
            out[BAINITE] = "bainitic ferrite"
        if f.get("austenite", 0) > 0 or (f.get("martensite", 0) > 0 and self.film_thickness > 0):
            out[AUSTENITE] = "austenite"
        return dict(sorted(out.items()))

    def expected_count(self, domain: Domain) -> float:
        import math

        return domain.volume / (math.pi * self.grain_size.moment(3) / 6.0)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TransformedStructure:
        rng, seed_info = make_rng(seed)
        parents, g = parent_grains(domain, self.grain_size, rng, self.texture)
        out = build(domain, parents, g, self.constituents(), rng)
        out.model, out.seed = self, seed_info
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fractions of the phases: the constituents' times the fractions of their
        phases (pearlite: the cementite fraction; the films of martensite and upper bainite and
        the carbides of lower bainite to first order: their thickness over the width of the
        laths, or the spacing of the carbides), the allotriomorphs left out."""
        f = self._fractions()
        out = {f"fraction_{k}": v for k, v in f.items()}
        phase = dict.fromkeys(self.phases, 0.0)
        phase[FERRITE] += f.get("ferrite", 0.0) + f.get("pearlite", 0.0) * (
            1.0 - self.cementite_fraction
        )
        phase[CEMENTITE] += f.get("pearlite", 0.0) * self.cementite_fraction
        lath = self.lath_width.mean() if self.lath_width is not None else None
        film = min(1.0, self.film_thickness / lath) if lath else 0.0
        m = f.get("martensite", 0.0)
        phase[MARTENSITE] += m * (1.0 - film)
        phase[AUSTENITE] += m * film + f.get("austenite", 0.0)
        b = f.get("bainite", 0.0)
        if self.bainite == "lower":
            c = min(1.0, self.carbide_thickness / self.carbide_spacing)
        else:
            c = film
        phase[BAINITE] += b * (1.0 - c)
        phase[CEMENTITE] += b * c
        for k, name in self.phases.items():
            out[f"volume_fraction_{name.replace(' ', '_')}"] = phase[k]
        return out
