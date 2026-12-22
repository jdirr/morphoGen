"""Multilayer composite laminates: plies of unidirectional composites, fabrics, mats, 3D
weaves, metals, ceramics and foams stacked along an axis (:mod:`morphogen.laminates`).

The model stacks its ``plies`` from the lower face of the box (raised by ``offset``), each a
slab of its thickness: a ply of the catalog of :mod:`morphogen.laminates.plies` by its
name, or a ply given by its values, at an ``angle`` (degrees, from the first axis of the
plane of the laminate), repeated ``count`` times; ``symmetric`` mirrors the plies given
above them. The plies of one kind share a phase, numbered from 1 in the order in which they
first appear (``outside`` beyond the stack, 0 by default). Their thicknesses are in metres,
those of the box in ``length_unit`` metres: by default those of the unit of the domain
(1e-6 for ``um``), and 1e-3 when it names none (a box in millimetres).

A realization is the stack of slabs (as the plates of the model ``sandwich``): exact
implicit functions, voxels, sections and meshes, the orientation of each ply in its
metadata. The theory is that of the laminate: the classical lamination theory
(:class:`~morphogen.laminates.clt.Laminate`): its thickness, its mass per unit area, its
membrane and bending moduli, ``A``, ``B`` and ``D``, the share of each phase in the stack and
the volume fraction of the phase 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from morphogen._utils import as_integer, as_number
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.seeding import SeedLike, make_rng
from morphogen.units import length_unit


@register
@dataclass(frozen=True)
class CompositeLaminate(Model):
    """A multilayer composite laminate (see the module): its ``plies`` from the lower face
    up, mappings of a ``ply`` (a name of the catalog of :mod:`morphogen.laminates`, or the
    values of a ply), an ``angle`` and a ``count``; ``symmetric``, ``axis``, ``offset``,
    ``outside`` and ``length_unit`` (metres per unit of the box; by default those of the
    unit of the domain)."""

    name = "composite_laminate"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "outside", 1: "first ply"}
    has_level_set: ClassVar[bool] = False
    count_label = "plies"

    plies: tuple = param(
        (), doc="The plies from the lower face up: mappings of a 'ply' (a name of the "
        "catalog, or its values), an 'angle' (degrees) and a 'count'", kind="json")  # fmt: skip
    symmetric: bool = param(False, doc="Mirror the plies given above them", kind="bool")
    axis: int = param(2, doc="The stacking direction (0: x, 1: y, 2: z)", kind="int")
    offset: float = param(0.0, doc="The lower face of the stack above the lower face of the "
                          "box", unit="length")  # fmt: skip
    outside: int = param(0, doc="The phase of the box beyond the stack", kind="int")
    length_unit: float | None = param(None, doc="The length of a unit of the box in metres "
                                      "(by default that of the unit of the domain, else "
                                      "1e-3: millimetres)")  # fmt: skip

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.plies:
            raise ValueError("plies: at least one")
        if self.length_unit is not None and not self.length_unit > 0.0:
            raise ValueError("length_unit: positive")
        if not self.offset >= 0.0:
            raise ValueError("offset: a length >= 0")
        normal = []
        for i, item in enumerate(self.plies):
            if isinstance(item, str):
                item = {"ply": item}
            if not isinstance(item, dict) or "ply" not in item:
                raise ValueError(f"plies[{i}]: a mapping with its 'ply'")
            unknown = set(item) - {"ply", "angle", "count"}
            if unknown:
                raise ValueError(f"plies[{i}]: unknown keys {sorted(unknown)}")
            count = as_integer(item.get("count", 1), f"plies[{i}].count")
            if count < 1:
                raise ValueError(f"plies[{i}].count: at least 1")
            try:
                self._ply(item["ply"])
            except ValueError as exc:
                raise ValueError(f"plies[{i}]: {exc}") from None
            angle = as_number(item.get("angle", 0.0), f"plies[{i}].angle")
            entry = {"ply": item["ply"], "angle": angle}
            if count != 1:
                entry["count"] = count
            normal.append(entry)
        object.__setattr__(self, "plies", tuple(normal))

    @staticmethod
    def _ply(spec):
        from morphogen.laminates.plies import Ply

        return Ply.from_config(spec)

    def stack(self) -> list[tuple]:
        """The plies from the lower face: ``(ply, angle)``."""
        out = []
        for item in self.plies:
            ply = self._ply(item["ply"])
            out.extend([(ply, item["angle"])] * int(item.get("count", 1)))
        if self.symmetric:
            out = out + out[::-1]
        return out

    @property
    def laminate(self):
        """The laminate (:class:`~morphogen.laminates.clt.Laminate`)."""
        from morphogen.laminates.clt import Laminate

        return Laminate(self.stack())

    def _kinds(self) -> list[str]:
        names = []
        for ply, _ in self.stack():
            if ply.name not in names:
                names.append(ply.name)
        return names

    def active_phases(self) -> dict[int, str]:
        names = self._kinds()
        out = {self.outside: "outside"} if self.outside not in range(1, len(names) + 1) else {}
        out.update({k + 1: name for k, name in enumerate(names)})
        return dict(sorted(out.items()))

    def _metres(self, domain: Domain | None = None) -> float:
        """The metres of a unit of the box: ``length_unit``, else those of the unit of the
        domain, a millimetre when it names none."""
        if self.length_unit is not None:
            return self.length_unit
        return length_unit("" if domain is None else domain.unit, 1e-3)

    def _sandwich(self, metres: float):
        from morphogen.models.sandwich import Sandwich

        names = self._kinds()
        layers = [{"thickness": ply.thickness / metres,
                   "phase": names.index(ply.name) + 1,
                   "name": f"{ply.name} {angle:g}°"} for ply, angle in self.stack()]  # fmt: skip
        return Sandwich(layers=tuple(layers), axis=self.axis, offset=self.offset,
                        outside=self.outside)  # fmt: skip

    @property
    def thickness(self) -> float:
        """The thickness of the stack, in units of the box (millimetres without a
        ``length_unit``)."""
        return self.laminate.thickness / self._metres()

    def generate(self, domain: Domain, seed: SeedLike = None):
        from morphogen.models.sandwich import SandwichStructure

        _, seed_info = make_rng(seed)
        sandwich = self._sandwich(self._metres(domain))
        sandwich._check_domain(domain)
        lower = float(domain.lower[self.axis]) + float(self.offset)
        layers = []
        for (ply, angle), layer in zip(self.stack(), sandwich._resolved(), strict=True):
            layer["lower"] += lower
            layer["upper"] += lower
            layer["angle"] = angle
            layer["ply"] = ply.name
            layers.append(layer)
        return SandwichStructure(domain, self.axis, layers, {}, self.outside, model=self,
                                 seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return float(len(self.stack()))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The laminate in closed form: its ``thickness`` (in units of the box) and
        ``areal_mass`` (kg/m^2), its membrane moduli ``Ex``, ``Ey``, ``Gxy``, ``nuxy``
        (Pa), ``A11`` to ``D66`` (SI), whether it is ``symmetric`` and ``balanced`` (1 or
        0), the share of each phase in the stack (``fraction_k``) and the volume fraction of
        the phase 1 in the box (``domain``) or in the stack."""
        lam = self.laminate
        metres = self._metres(domain)
        out: dict[str, float] = {"thickness": lam.thickness / metres,
                                 "areal_mass": lam.mass}  # fmt: skip
        out.update({k: v for k, v in lam.membrane().items() if k != "nuyx"})
        for name, (i, j) in (("11", (0, 0)), ("12", (0, 1)), ("22", (1, 1)), ("66", (2, 2)),
                             ("16", (0, 2)), ("26", (1, 2))):  # fmt: skip
            out["A" + name] = float(lam.A[i, j])
            out["B" + name] = float(lam.B[i, j])
            out["D" + name] = float(lam.D[i, j])
        out["symmetric"] = float(lam.symmetric)
        out["balanced"] = float(lam.balanced)
        names = self._kinds()
        shares = {k + 1: 0.0 for k in range(len(names))}
        for ply, _ in self.stack():
            shares[names.index(ply.name) + 1] += ply.thickness / metres
        total = out["thickness"]
        for phase, value in shares.items():
            out[f"fraction_{phase}"] = value / total
        if domain is None:
            out["volume_fraction"] = shares[1] / total
        else:
            length = float(domain.lengths[self.axis])
            if self.offset + total <= length * (1.0 + 1e-12):
                out["volume_fraction"] = shares[1] / length
        return out
