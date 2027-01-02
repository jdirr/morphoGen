"""Hybrid architectures: two models blended across a transition (multi-morphology).

The solid of each model is the set where its function ``phi_i`` (its level set: a signed
distance or a first-order distance, negative inside) is negative; the hybrid is the set
where

    phi = alpha phi_1 + (1 - alpha) phi_2,        alpha = 1 / (1 + exp(G / w)),

is negative, ``G`` the signed distance to the surface of the transition and ``w`` its
width: a plane across an axis (``linear``, ``G = x_a - position``), a cylinder about an
axis (``cylindrical``, ``G = r - radius``) or a sphere (``spherical``, ``G = |x - c| -
radius``). The first model lies below the plane, inside the cylinder or the sphere, the
second beyond; within a few widths of the surface the two functions mix and the two
architectures merge into each other continuously (the blending of level sets of Yang et
al. 2014). Blending distances rather than raw functions makes any two models with implicit
functions mix alike, a gyroid with a strut lattice as well as two TPMS.

Before they are blended, the functions are bounded, ``D tanh(phi_i / D)``: their zero
sets and their slopes at the surfaces are kept, while their values far from the surfaces,
where first-order distances grow without bound near the critical points of a function,
stay within ``D`` (``scale``: by default the larger median ``|phi_i|`` of the two models
over the domain; that of a function known on grids only, such as a hollow TPMS, is taken on
64 cells along its longest edge, approximate when it holds many cells of the structure).

**The junction.** The bare blend of two walls is thinner than either: the solid of a gyroid
sheet and that of a Schwarz P sheet of the same fraction, 0.2, fall to 0.1 or less where
they mix. With ``junction: density`` (the default) the solid is ``phi <= s(alpha)``, the
level ``s`` such that the blend at a constant weight has the densities of the two models in
proportion to their weights (:mod:`morphogen.models.blending`), ``s = 0`` beyond the
transition. ``junction: blend`` keeps the bare blend. What is left at the junction, its
thinnest section and whether the two sides hold together, is measured by
:func:`morphogen.morphology.junctions.junctions` (``analysis: [junctions]``).

The slope of the blend is at most ``max(L_1, L_2) + D / 2w``, and that of ``s`` over ``4w``
more (the slope of ``alpha`` is ``1 / 4w`` at most). The blend is not periodic: layers that
repeat are arrangements of cells (:mod:`morphogen.models.cell_arrangement`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.special import expit

from morphogen._utils import check_positive
from morphogen.domain import Domain
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.blending import (
    BlendedStructure,
    blend_settings,
    check_blended,
    realize,
)
from morphogen.seeding import SeedLike

TRANSITIONS = ("linear", "cylindrical", "spherical")


@register_kind
class HybridStructure(BlendedStructure):
    """Two realizations blended across a transition (see the module)."""

    kind = "hybrid"

    def __init__(
        self,
        domain,
        parts,
        transition,
        axis,
        position,
        radius,
        center,
        width,
        scale,
        levels=None,
        **kw,
    ):
        super().__init__(domain, parts, width, scale, levels, **kw)
        if transition not in TRANSITIONS:
            raise ValueError(f"transition: one of {', '.join(TRANSITIONS)}")
        self.transition = transition
        self.axis = int(axis)
        self.position = float(position)
        self.radius = float(radius)
        self.center = np.asarray(center, dtype=float)

    # -- the transition ----------------------------------------------------------------------

    def signed_distance(self, points) -> np.ndarray:
        """``G``: the signed distance of the points to the surface of the transition
        (negative on the side of the first model)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.transition == "linear":
            return p[:, self.axis] - self.position
        d = p - self.center
        if self.transition == "cylindrical":
            d[:, self.axis] = 0.0
        return np.linalg.norm(d, axis=1) - self.radius

    def weight(self, points) -> np.ndarray:
        """``alpha``: the weight of the first model at the points."""
        return expit(-self.signed_distance(points) / self.width)

    def weights(self, points) -> np.ndarray:
        """The weights ``alpha`` and ``1 - alpha`` of the two models at the points."""
        a = self.weight(points)
        return np.stack([a, 1.0 - a])

    def _weight_slope(self) -> float:
        return 1.0 / (2.0 * self.width)

    # -- description -------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"transition": self.transition}
        for k, part in enumerate(self.parts):
            out.update({f"c{k}_{key}": value for key, value in part.summary().items()})
        return out

    def _geometry(self) -> dict:
        return {
            **self._blend_geometry(),
            "transition": self.transition,
            "axis": self.axis,
            "position": self.position,
            "radius": self.radius,
            "center": self.center.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = [Microstructure.from_dict(d) for d in geometry["parts"]]
        return cls(
            domain,
            parts,
            geometry["transition"],
            geometry["axis"],
            geometry["position"],
            geometry["radius"],
            geometry["center"],
            geometry["width"],
            geometry["scale"],
            geometry.get("levels"),
            **kwargs,
        )


@register
@dataclass(frozen=True)
class Hybrid(Model):
    """Two models blended across a plane, a cylinder or a sphere (multi-morphology
    architectures, see the module): the first below the plane, inside the cylinder or the
    sphere, the second beyond, merging into each other within a few widths."""

    name = "hybrid"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "solid"}
    supports_periodic: ClassVar[bool] = False

    models: tuple = param(
        (), doc="The two models blended: mappings with a 'type' key and their parameters",
        kind="models",
    )  # fmt: skip
    transition: str = param(
        "linear",
        doc="linear (a plane across axis), cylindrical (a cylinder about axis) or spherical "
        "(a sphere about center)",
        kind="str",
    )
    axis: int = param(2, doc="Axis across the plane, or of the cylinder: 0, 1 or 2", kind="int")
    position: float | None = param(
        None,
        doc="Linear: the coordinate of the plane along axis (default: the middle of the domain)",
        unit="length",
    )
    radius: float | None = param(
        None,
        doc="Cylindrical and spherical: the radius of the surface (default: a quarter of the "
        "smallest edge of the domain across the axis)",
        unit="length",
    )
    center: tuple[float, ...] | None = param(
        None,
        doc="Cylindrical and spherical: the centre (default: the centre of the domain)",
        kind="floats",
        unit="length",
    )
    width: float = param(
        0.1,
        doc="Width w of the transition: alpha = 1 / (1 + exp(G / w)), G the signed distance "
        "to the surface (90 % of the change within 4.4 w)",
        unit="length",
    )

    scale: float | None = param(
        None,
        doc="Length D that bounds the functions in the blend, D tanh(phi / D) (default: the "
        "larger median |phi| of the two models over the domain)",
        unit="length",
    )
    junction: str = param(
        "density",
        doc="density: where the two models mix, the solid keeps their densities in "
        "proportion to their weights; blend: the bare blend of their functions, thinner",
        kind="str",
    )

    def _validate(self) -> None:
        if len(self.models) != 2:
            raise ValueError("models: exactly two models to blend")
        check_blended(self.models, self.junction)
        if self.transition not in TRANSITIONS:
            raise ValueError(f"transition: one of {', '.join(TRANSITIONS)}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        check_positive(self.width, "width")
        if self.scale is not None:
            check_positive(self.scale, "scale")
        if self.radius is not None:
            check_positive(self.radius, "radius")
        if self.center is not None and len(self.center) != 3:
            raise ValueError("center: three coordinates")

    def _surface(self, domain: Domain) -> tuple[float, float, np.ndarray]:
        """The position, radius and centre of the transition in a domain (their defaults)."""
        a = self.axis
        position = (
            float(domain.center[a]) if self.position is None else float(self.position)
        )  # fmt: skip
        center = domain.center if self.center is None else np.asarray(self.center, dtype=float)
        if self.radius is not None:
            radius = float(self.radius)
        else:
            edges = domain.lengths if self.transition == "spherical" else np.delete(
                domain.lengths, a
            )  # fmt: skip
            radius = 0.25 * float(np.min(edges))
        return position, radius, center

    def generate(self, domain: Domain, seed: SeedLike = None) -> HybridStructure:
        self._check_domain(domain)
        parts, seed_info = realize(self.models, domain, seed)
        position, radius, center = self._surface(domain)
        scale, levels = blend_settings(parts, domain, self.scale, self.width, self.junction)
        return HybridStructure(
            domain,
            parts,
            self.transition,
            self.axis,
            position,
            radius,
            center,
            self.width,
            scale,
            levels,
            model=self,
            seed=seed_info,
        )

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """None in closed form: the transition mixes the two solids (see the module)."""
        return {}
