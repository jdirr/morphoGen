"""The grains of a metal printed by a laser that melts powder layer by layer.

Each track melts again what lies under its melt pool, a half ellipsoid of the given width and
depth, and the liquid solidifies behind it from the grains at its border: the crystals grow
fastest along their ``<100>`` axes, and those whose axes lie along the heat flow take the place
of the others from a layer to the next. The scan (the distance between tracks, the thickness of
the layers, the angle of the tracks of each layer) thus shapes the grains and their texture.

**The pool.** A pool of width ``W``, depth ``D`` and length ``L`` moves at the speed ``v``. The
point at the distance ``y`` from the axis of the track and at the depth ``z`` is melted where
``(2 y / W)^2 + (z / D)^2 < 1``, and leaves the liquidus when the tail of the pool passes it:
``(L - W/2) sqrt(1 - (2 y / W)^2 - (z / D)^2) / v`` after the beam (the front is taken as round:
``W/2`` of the length lies ahead). It cools from there at ``cooling_rate``.

**The growth** (:mod:`morphogen.kernels.solidification`). The tips of the dendrites advance at a
velocity ``a dT + b dT^2 + c dT^3`` of the local undercooling ``dT``, constant above
``freezing_range``; an octahedron per cell carries the shape of its grain (Gandin & Rappaz
1997). ``nuclei`` heterogeneous nuclei per unit of volume start new grains at the undercoolings
of a normal law. The default velocities are those that ExaCA uses for IN625 (Rolchigo et al.
2022).

**The box.** The layers are printed on a substrate of random grains; the ``run_in`` first ones
under the domain, and a border around it as wide as the pool, are computed and left out. A cell
that no track melts is a void of the layer (phase 0): the lack of fusion of a hatch too wide or
of a pool too shallow. The part is not periodic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen._utils import check_positive
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.lattice_field import LatticeField
from morphogen.orientations import euler_to_matrix, random_orientations
from morphogen.seeding import SeedLike, make_rng

#: Metres in the units of length of a domain (``""``: micrometres)
METRES = {"": 1e-6, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "mm": 1e-3, "nm": 1e-9, "m": 1.0}


@register
@dataclass(frozen=True)
class LaserGrains(Model):
    """Grains grown epitaxially, track by track and layer by layer, behind the melt pool of a
    laser (:mod:`morphogen.models.laser_grains`)."""

    name: ClassVar[str] = "laser_grains"
    title: ClassVar[str] = "Grains of a metal printed by laser powder bed fusion"
    supports_periodic: ClassVar[bool] = False
    has_level_set: ClassVar[bool] = False
    count_label = "grains"
    crystal_orientations: ClassVar[bool] = True
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "grains"}

    width: float = param(133.0, doc="Width of the melt pool", unit="length")
    depth: float = param(38.0, doc="Depth of the melt pool", unit="length")
    length: float = param(782.0, doc="Length of the melt pool", unit="length")
    speed: float = param(800.0, doc="Speed of the laser", unit="mm/s")
    cooling_rate: float = param(
        9.35e5, doc="Rate at which the metal cools behind the pool", unit="K/s"
    )
    hatch: float = param(100.0, doc="Distance between neighbouring tracks", unit="length")
    layer: float = param(20.0, doc="Thickness of the layers, along z", unit="length")
    angles: tuple[float, ...] = param(
        (0.0, 90.0),
        doc="Angles of the tracks from x in the successive layers, taken in turn",
        unit="degrees",
        kind="floats",
    )
    rotation: float = param(
        0.0, doc="Angle added from a layer to the next (67 on many machines)", unit="degrees"
    )
    shift: float = param(
        0.0,
        doc="Shift of the tracks from a layer to the next, as a share of the hatch (0.5: over "
        "the borders of the layer below)",
    )
    alternate: bool = param(True, doc="Neighbouring tracks run in opposite directions", kind="bool")
    cell: float = param(4.0, doc="Side of the cells of the computation", unit="length")
    growth: tuple[float, ...] = param(
        (2.2196e-3, 1.0533e-4, -1.0302e-7),
        doc="Coefficients of the velocity of the dendrite tips (m/s): of the undercooling "
        "(K), of its square and of its cube",
        kind="floats",
    )
    freezing_range: float = param(
        210.0, doc="Undercooling above which the velocity no longer grows", unit="K"
    )
    nuclei: float = param(
        0.0, doc="Nuclei per unit of volume of the liquid, at each solidification", unit="1/volume"
    )
    nucleation: tuple[float, ...] = param(
        (5.0, 0.5),
        doc="Mean and standard deviation of the undercoolings of the nuclei (K)",
        kind="floats",
    )
    substrate_grain: float = param(
        20.0, doc="Mean diameter of the grains of the substrate", unit="length"
    )
    run_in: float = param(200.0, doc="Height printed under the domain and left out", unit="length")

    def _validate(self) -> None:
        for name in ("width", "depth", "length", "speed", "cooling_rate", "hatch", "layer",
                     "cell", "freezing_range", "substrate_grain"):  # fmt: skip
            check_positive(getattr(self, name), name)
        if self.length <= self.width / 2:
            raise ValueError("length: more than half the width of the melt pool")
        if self.run_in < 0 or self.nuclei < 0:
            raise ValueError("run_in and nuclei: not negative")
        if len(self.angles) == 0:
            raise ValueError("angles: one angle at least")
        if len(self.growth) != 3 or len(self.nucleation) != 2 or min(self.nucleation) < 0:
            raise ValueError("growth: three coefficients; nucleation: a mean and a deviation")
        under = np.linspace(0.0, self.freezing_range, 201)[1:]
        if np.any(np.polyval([*self.growth[::-1], 0.0], under) <= 0):
            raise ValueError("growth: a velocity that is positive up to the freezing range")
        if self.cell > min(self.layer, self.width / 4):
            raise ValueError("cell: at most the thickness of a layer and a quarter of the width")

    def generate(self, domain: Domain, seed: SeedLike = None) -> LatticeField:
        if domain.periodic:
            raise ValueError("laser_grains: a printed part is not periodic")
        if domain.unit not in METRES:
            raise ValueError(f"laser_grains: a domain in one of {sorted(METRES)}")
        rng, seed_info = make_rng(seed)
        inner = np.maximum(1, np.rint(np.asarray(domain.size) / self.cell).astype(int))
        side = math.ceil(self.width / self.cell)
        # a whole number of layers under the domain, on a substrate deeper than the pool
        layers_under = math.ceil(self.run_in / self.layer)
        bottom = math.ceil(self.depth / self.cell) + 2
        under = bottom + math.ceil(layers_under * self.layer / self.cell)
        shape = (inner[0] + 2 * side, inner[1] + 2 * side, under + inner[2])
        labels, angles, count = self._print(shape, bottom, METRES[domain.unit], rng)
        labels = labels[side : side + inner[0], side : side + inner[1], under:]
        present, compact = np.unique(labels[labels >= 0], return_inverse=True)
        cells = np.full(labels.shape, -1, dtype=np.int32)
        cells[labels >= 0] = compact
        attributes = {
            "layers": count,
            "unmelted": float(np.mean(cells < 0)),
        }
        return LatticeField(domain, (cells >= 0).astype(np.uint8), labels=cells,
                            orientations=angles[present], attributes=attributes, model=self,
                            seed=seed_info)  # fmt: skip

    def _print(self, shape, bottom: int, metre: float, rng):
        """The labels of the grains of a box of cells whose ``bottom`` first planes are the
        substrate, the Bunge angles of the grains, and the number of layers."""
        from morphogen.kernels.solidification import EMPTY, LIQUID, solidify

        nx, ny, nz = shape
        a = self.cell
        law = np.asarray(self.growth, dtype=float) / (a * metre)  # cells per second
        speed = self.speed * 1e-3 / (a * metre)
        half, depth = self.width / (2 * a), self.depth / a
        tail = self.length / a - half
        # the substrate: the cells of random points
        volume = nx * ny * bottom * a**3
        count = max(1, round(volume / (math.pi / 6 * self.substrate_grain**3)))
        seeds = rng.random((count, 3)) * (nx, ny, bottom)
        grain = np.full(shape, EMPTY, dtype=np.int32)
        points = np.indices((nx, ny, bottom)).reshape(3, -1).T + 0.5
        grain[:, :, :bottom] = cKDTree(seeds).query(points)[1].reshape(nx, ny, bottom)
        angles = [random_orientations(rng, count)]
        axes = euler_to_matrix(angles[0])
        x, y = np.arange(nx) + 0.5 - nx / 2, np.arange(ny) + 0.5 - ny / 2
        origin = rng.random() * self.hatch / a  # of the tracks of the first layer
        hatch, layers = self.hatch / a, math.ceil((nz - bottom) * a / self.layer - 1e-9)
        for k in range(layers):
            top = bottom + (k + 1) * self.layer / a
            low = max(0, math.floor(top - depth) - 1)
            high = min(nz, math.ceil(top - 0.5))  # the planes of centres under the top
            z = top - (np.arange(low, high) + 0.5)
            turn = math.radians(self.angles[k % len(self.angles)] + k * self.rotation)
            c, s = math.cos(turn), math.sin(turn)
            along, across = c * x[:, None] + s * y[None], c * y[None] - s * x[:, None]
            offset = (origin + k * self.shift * hatch) % hatch
            first = math.floor((across.min() - half - offset) / hatch)
            last = math.ceil((across.max() + half - offset) / hatch)
            for n in range(first, last + 1):
                off = across - (n * hatch + offset)
                near = np.abs(off) < half + 1.8  # the pool and the solid cells that it wets
                if not near.any():
                    continue
                ix, iy = np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))
                box = np.s_[ix[0] : ix[-1] + 1, iy[0] : iy[-1] + 1, low:high]
                off, way = off[box[:2]], along[box[:2]]
                inside = 1.0 - (off[..., None] / half) ** 2 - (z / depth) ** 2
                if not (inside > 0).any():
                    continue
                if self.alternate and n % 2:
                    way = -way
                liquidus = (way[..., None] + tail * np.sqrt(np.maximum(inside, 0.0))) / speed
                part = np.ascontiguousarray(grain[box])
                part[inside > 0] = LIQUID
                sites, times, euler = self._nuclei(part, liquidus, metre, rng)
                if len(sites):
                    angles.append(euler)
                    axes = np.concatenate([axes, euler_to_matrix(euler)])
                first_nucleus = len(axes) - len(sites)
                work = (np.zeros((*part.shape, 3)), np.zeros(part.shape), np.zeros(part.shape))
                solidify(part, axes, np.ascontiguousarray(liquidus), self.cooling_rate, law,
                         self.freezing_range, sites, times, first_nucleus, *work)  # fmt: skip
                part[part == LIQUID] = EMPTY  # no solid around it
                grain[box] = part
        return grain, np.concatenate(angles), layers

    def _nuclei(self, part, liquidus, metre: float, rng):
        """The cells, the times and the orientations of the nuclei of a pool."""
        if self.nuclei == 0:
            return np.empty(0, np.int64), np.empty(0), np.empty((0, 3))
        from morphogen.kernels.solidification import LIQUID

        cells = np.flatnonzero(part == LIQUID)
        count = rng.poisson(self.nuclei * self.cell**3 * len(cells))
        sites = rng.choice(cells, size=min(count, len(cells)), replace=False)
        under = np.maximum(rng.normal(*self.nucleation, size=len(sites)), 0.0)
        times = liquidus.ravel()[sites] + under / self.cooling_rate
        return sites, times, random_orientations(rng, len(sites))


__all__ = ["METRES", "LaserGrains"]
