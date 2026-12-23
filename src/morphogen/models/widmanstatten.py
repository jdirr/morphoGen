"""Widmanstätten structures: plates of a product phase on the habit planes of the grains of its
parent (:mod:`morphogen.models.transformed`), the plates of the transformations by
displacement and diffusion that Widmanstätten saw in iron meteorites and that steels,
titanium and copper alloys show alike.

The parent grains are the cells of a Laguerre tessellation of packed spheres of a law of
equivalent diameters (``grain_size``), of random crystals or of a texture. The ``pattern``:

* ``sideplates``: colonies of parallel plates growing from the boundaries of the parent grains
  into them, within ``growth_length`` of the boundaries (the sideplates of Widmanstätten
  ferrite in austenite, of α in β): the region divided among the germs of the colonies
  (``colony_size``), each colony of one variant of the ``relationship`` (``KS``, ``NW``,
  ``Burgers``; ``none``: a plane of the ``habit`` family at random), its plates of
  ``plate_thickness`` on its habit plane, a ``spacing`` apart (a law per colony);
* ``intersecting``: the plates of every plane of the ``habit`` family across the whole parent,
  ``plate_thickness`` thick and a ``spacing`` apart, each family at a random offset (the
  octahedral pattern of the kamacite plates of octahedrites on the four {111} of their
  taenite), each family of a variant of the relationship on its plane.

The boundaries of the parent grains may be lined with allotriomorphs of the product
(``allotriomorph_thickness``). The phases: 0 the parent (the matrix), 1 the plates and
allotriomorphs; every label has its crystal (the parent's, the variants of the plates).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from morphogen._utils import check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.particles import family_directions
from morphogen.models.transformed import Constituent, TransformedStructure, build, parent_grains
from morphogen.orientations import OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

PATTERNS = ("sideplates", "intersecting")


@register
@dataclass(frozen=True)
class Widmanstatten(Model):
    """Widmanstätten structures (see :mod:`morphogen.models.widmanstatten`): plates on the
    habit planes of the parent grains, in colonies of sideplates grown from their boundaries
    or across them on every plane of a family, with allotriomorphs along the boundaries."""

    name = "widmanstatten"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {0: "parent", 1: "plates"}
    has_level_set: ClassVar[bool] = False
    count_label = "parent grains"
    oriented: ClassVar[bool] = True

    pattern: str = param("sideplates", doc="sideplates or intersecting", kind="str")
    grain_size: Distribution = param(
        Constant(100.0),
        doc="The equivalent diameter of the parent grains",
        kind="distribution",
        unit="length",
    )
    texture: OrientationDistribution | None = param(
        None, doc="The texture of the parent grains (default uniform)", kind="orientation"
    )
    relationship: str = param(
        "KS",
        doc="The orientation relationship of the plates: KS, NW, Burgers or none",
        kind="str",
    )
    habit: str | None = param(
        None,
        doc="The family of the habit planes (default: the parent plane of the relationship; "
        "{111} without one)",
        kind="str",
    )
    plate_thickness: float = param(2.0, doc="The thickness of the plates", unit="length")
    spacing: Distribution = param(
        Constant(10.0),
        doc="The distance between the plates (a law per colony)",
        kind="distribution",
        unit="length",
    )
    colony_size: float = param(30.0, doc="Sideplates: the size of the colonies", unit="length")
    growth_length: float | None = param(
        None,
        doc="Sideplates: how far the plates grow from the boundaries (default: across the grains)",
        unit="length",
    )
    allotriomorph_thickness: float = param(
        0.0, doc="The thickness of the allotriomorphs along the boundaries", unit="length"
    )

    def _validate(self) -> None:
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern: {' or '.join(PATTERNS)}, got {self.pattern!r}")
        if self.relationship not in ("KS", "NW", "Burgers", "none"):
            raise ValueError("relationship: KS, NW, Burgers or none")
        if self.habit is not None:
            family_directions(self.habit, "habit")
        check_positive(self.plate_thickness, "plate_thickness")
        check_positive(self.colony_size, "colony_size")
        if self.growth_length is not None:
            check_positive(self.growth_length, "growth_length")
        check_positive(self.allotriomorph_thickness, "allotriomorph_thickness", allow_zero=True)
        if not self.plate_thickness < self.spacing.mean():
            raise ValueError("plate_thickness: below the mean spacing of the plates")

    def constituent(self) -> Constituent:
        relation = None if self.relationship == "none" else self.relationship
        habit = self.habit
        if habit is None and (relation is None or self.pattern == "intersecting"):
            habit = "{111}" if relation != "Burgers" else "{110}"
        return Constituent(
            "plates",
            "plates",
            1.0,
            phase=1,
            second_phase=0,
            orientation=relation or "random",
            pattern=self.pattern,
            colony_size=self.colony_size,
            spacing=self.spacing,
            habit=habit,
            plate_thickness=self.plate_thickness,
            growth_length=math.inf if self.growth_length is None else self.growth_length,
            boundary_thickness=self.allotriomorph_thickness,
            boundary_phase=1,
            boundary_orientation=relation or "random",
        )

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / (math.pi * self.grain_size.moment(3) / 6.0)

    def generate(self, domain: Domain, seed: SeedLike = None) -> TransformedStructure:
        rng, seed_info = make_rng(seed)
        parents, g = parent_grains(domain, self.grain_size, rng, self.texture)
        out = build(domain, parents, g, [self.constituent()], rng)
        out.model, out.seed = self, seed_info
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fraction of plates of one family of parallel plates, ``t / E[s]`` (sideplates:
        in the region they grow in; the intersecting families together are counted by the
        realization)."""
        f = self.plate_thickness / self.spacing.mean()
        out = {"plate_fraction_of_a_family": f}
        if self.pattern == "sideplates" and self.growth_length is None:
            out["volume_fraction_plates"] = f
        return out
