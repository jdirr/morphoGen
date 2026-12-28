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
2022). ``growth_law`` takes the other forms of its laws: ``a dT^b + c`` (``power``) and
``a exp(b dT) + c`` (``exponential``).

**Two phases** (``second_growth``). An austenitic steel can solidify as ferrite, which turns into
austenite before the next track (Rolchigo et al. 2027). The crystals at the border of the pool
are austenite and grow on as austenite, whatever they had solidified as; a nucleus takes the
phase that grows the faster at its undercooling, ferrite in 316L, and keeps it as it grows, so
that ferrite takes over the middle of the pool where the front is fast. The ferrite then turns
into austenite of the same orientation, grain for grain: the part is of one phase, and phase 2 of
the result only tells the metal that solidified as the second one, as etching does.
:data:`STEEL_316L` holds the laws and the nuclei of 316L.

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

from morphogen import settings
from morphogen._utils import check_positive
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.lattice_field import LatticeField
from morphogen.orientations import euler_to_matrix, random_orientations
from morphogen.seeding import SeedLike, make_rng

#: Metres in the units of length of a domain (``""``: micrometres)
METRES = {"": 1e-6, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "mm": 1e-3, "nm": 1e-9, "m": 1.0}
#: The laws of growth, with the coefficients that each takes
LAWS = {"cubic": (3,), "power": (2, 3), "exponential": (2, 3)}
#: The parameters of 316L that solidifies as austenite and ferrite, in a domain in micrometres:
#: the laws of growth of ExaCA (its file ``SS316L_AusteniteFerrite.json``), fitted to a model of
#: dendrites, the undercooling of both from the liquidus of the ferrite, and the nuclei that
#: Rolchigo et al. (2027) fitted to a micrograph, 2.72e14 per m3
STEEL_316L = {
    "growth_law": "power",
    "growth": (3.1718e-18, 12.024),
    "freezing_range": 24.9,
    "second_law": "exponential",
    "second_growth": (5.6442e-5, 0.37259),
    "second_range": 23.9,
    "nuclei": 2.72e-4,
    "nucleation": (2.94, 0.98),
}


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
    phases: ClassVar[dict[int, str]] = {
        0: "void",
        1: "grains",
        2: "grains solidified as the second phase",
    }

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
        "(K), of its square and of its cube, or a, b and c (0 if left out) of the other laws",
        kind="floats",
    )
    growth_law: str = param(
        "cubic",
        doc="Law of the velocity of the tips: cubic, power (a dT^b + c) or exponential "
        "(a exp(b dT) + c)",
        kind="str",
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
    second_growth: tuple[float, ...] = param(
        (),
        doc="Coefficients of the velocity of a second phase, that of the nuclei where it grows "
        "faster and that turns into the first one on cooling (none: one phase)",
        kind="floats",
    )
    second_law: str = param(
        "exponential", doc="Law of the velocity of the second phase, as growth_law", kind="str"
    )
    second_range: float = param(
        23.9, doc="Undercooling above which the velocity of the second phase is constant", unit="K"
    )
    substrate_grain: float = param(
        20.0, doc="Mean diameter of the grains of the substrate", unit="length"
    )
    run_in: float = param(200.0, doc="Height printed under the domain and left out", unit="length")

    def _validate(self) -> None:
        for name in ("width", "depth", "length", "speed", "cooling_rate", "hatch", "layer",
                     "cell", "freezing_range", "second_range",
                     "substrate_grain"):  # fmt: skip
            check_positive(getattr(self, name), name)
        if self.length <= self.width / 2:
            raise ValueError("length: more than half the width of the melt pool")
        if self.run_in < 0 or self.nuclei < 0:
            raise ValueError("run_in and nuclei: not negative")
        if len(self.angles) == 0:
            raise ValueError("angles: one angle at least")
        if len(self.nucleation) != 2 or min(self.nucleation) < 0:
            raise ValueError("nucleation: a mean and a deviation, not negative")
        self._law("growth", self.growth_law, self.growth, self.freezing_range)
        if len(self.second_growth):
            self._law("second_growth", self.second_law, self.second_growth, self.second_range)
        if self.cell > min(self.layer, self.width / 4):
            raise ValueError("cell: at most the thickness of a layer and a quarter of the width")

    def active_phases(self) -> dict[int, str]:
        """The second phase only where it has a law of growth."""
        return {k: v for k, v in self.phases.items() if k < 2 or len(self.second_growth)}

    @staticmethod
    def _law(name: str, kind: str, coefficients, limit: float) -> np.ndarray:
        """A law of growth as the kernel takes it, in m/s and K."""
        from morphogen.kernels import solidification

        if kind not in LAWS:
            raise ValueError(f"{name}: a law among {sorted(LAWS)}, got {kind!r}")
        if len(coefficients) not in LAWS[kind]:
            raise ValueError(f"{name}: {' or '.join(map(str, LAWS[kind]))} coefficients for "
                             f"the law {kind}, got {len(coefficients)}")  # fmt: skip
        if kind == "power" and coefficients[1] < 1:
            raise ValueError(f"{name}: a power of 1 at least")
        law = np.zeros(5)
        law[0], law[4] = getattr(solidification, kind.upper()), limit
        law[1 : 1 + len(coefficients)] = coefficients
        velocities = [solidification._velocity(u, law) for u in np.linspace(0, limit, 201)[1:]]
        if min(velocities) <= 0:
            raise ValueError(f"{name}: a velocity that is positive up to the freezing range")
        return law

    def laws(self) -> np.ndarray:
        """The laws of growth of the phases, one per row (their kind, their coefficients, in m/s
        and K, and the undercooling above which the velocity is constant)."""
        laws = [self._law("growth", self.growth_law, self.growth, self.freezing_range)]
        if len(self.second_growth):
            laws.append(
                self._law("second_growth", self.second_law, self.second_growth, self.second_range)
            )
        return np.array(laws)

    def velocities(self, undercooling) -> np.ndarray:
        """The velocities of the tips of each phase (m/s) at undercoolings (K): an array
        ``(phases, ...)``."""
        from morphogen.kernels.solidification import _velocity

        under = np.asarray(undercooling, dtype=float)
        found = [[_velocity(u, law) for u in under.ravel()] for law in self.laws()]
        return np.array(found).reshape(-1, *under.shape)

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
        labels, phases, angles, count, scan = self._print(shape, bottom, METRES[domain.unit], rng)
        window = np.s_[side : side + inner[0], side : side + inner[1], under:]
        labels, phases = labels[window], phases[window]
        present, compact = np.unique(labels[labels >= 0], return_inverse=True)
        cells = np.full(labels.shape, -1, dtype=np.int32)
        cells[labels >= 0] = compact
        attributes = {
            "layers": count,
            "unmelted": float(np.mean(cells < 0)),
            "last_scan": scan,
        }
        if len(self.second_growth):
            attributes["second_phase"] = float(np.sum(phases == 2) / max(1, np.sum(phases > 0)))
        return LatticeField(domain, phases, labels=cells,
                            orientations=angles[present], attributes=attributes, model=self,
                            seed=seed_info)  # fmt: skip

    def _print(self, shape, bottom: int, metre: float, rng):
        """The labels of the grains of a box of cells whose ``bottom`` first planes are the
        substrate, the phases that the cells solidified as (from 1), the Bunge angles of the
        grains, the number of layers, and the scan of the last one: the angle of its tracks to x
        (degrees) and the distance of one of them to the centre of the box, along the normal
        ``(-sin, cos)``."""
        from morphogen.kernels.solidification import EMPTY, LIQUID, solidify

        nx, ny, nz = shape
        a = self.cell
        laws = self.laws()
        for law in laws:  # cells per second
            law[[1, 2, 3] if self._cubic(law) else [1, 3]] /= a * metre
        speed = self.speed * 1e-3 / (a * metre)
        half, depth = self.width / (2 * a), self.depth / a
        tail = self.length / a - half
        grain = np.full(shape, EMPTY, dtype=np.int32)
        solid = np.zeros(shape, dtype=np.uint8)
        solid[:, :, :bottom] = 1
        grain[:, :, :bottom], count = self._random_grains((nx, ny, bottom), a,
                                                          self.substrate_grain, rng)  # fmt: skip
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
                melted = inside > 0
                part[melted] = LIQUID
                sites, times, kinds, euler = self._nuclei(part, liquidus, laws, rng)
                if len(sites):
                    angles.append(euler)
                    axes = np.concatenate([axes, euler_to_matrix(euler)])
                first_nucleus = len(axes) - len(sites)
                phase = np.zeros(part.shape, dtype=np.uint8)
                work = (np.zeros((*part.shape, 3)), np.zeros(part.shape), np.zeros(part.shape))
                solidify(part, axes, np.ascontiguousarray(liquidus), self.cooling_rate, laws,
                         sites, times, kinds, first_nucleus, phase, *work)  # fmt: skip
                lost = part == LIQUID  # no solid around it
                part[lost] = EMPTY
                grain[box] = part
                solid[box][melted] = phase[melted] + 1
                solid[box][lost] = 0
        scan = [math.degrees(turn) % 360.0, float(offset * a)]
        return grain, solid, np.concatenate(angles), layers, scan

    @staticmethod
    def _random_grains(shape, cell: float, diameter: float, rng) -> tuple[np.ndarray, int]:
        """The labels of the cells of random points in a box, grains of a mean ``diameter``, and
        their number."""
        volume = shape[0] * shape[1] * shape[2] * cell**3
        count = max(1, round(volume / (math.pi / 6 * diameter**3)))
        near = cKDTree(rng.random((count, 3)) * shape)
        labels = np.empty(shape, dtype=np.int32)
        plane = np.indices((1, *shape[1:])).reshape(3, -1).T + 0.5
        for i in range(shape[0]):  # (a plane at a time holds little memory)
            points = plane + np.array([i, 0, 0])
            labels[i] = near.query(points, workers=settings.workers())[1].reshape(shape[1:])
        return labels, count

    @staticmethod
    def _cubic(law) -> bool:
        from morphogen.kernels.solidification import CUBIC

        return law[0] == CUBIC

    def _nuclei(self, part, liquidus, laws, rng):
        """The cells, the times, the phases and the orientations of the nuclei of a pool: each
        of the phase that grows the faster at its undercooling (the second one if they are
        equal)."""
        from morphogen.kernels.solidification import LIQUID

        if self.nuclei == 0:
            return np.empty(0, np.int64), np.empty(0), np.empty(0, np.uint8), np.empty((0, 3))
        cells = np.flatnonzero(part == LIQUID)
        count = rng.poisson(self.nuclei * self.cell**3 * len(cells))
        sites = rng.choice(cells, size=min(count, len(cells)), replace=False)
        under, phases = self._undercoolings(len(sites), laws, rng)
        times = liquidus.ravel()[sites] + under / self.cooling_rate
        return sites, times, phases, random_orientations(rng, len(sites))

    def _undercoolings(self, count: int, laws, rng) -> tuple[np.ndarray, np.ndarray]:
        """The undercoolings of nuclei, and the phase of each."""
        from morphogen.kernels.solidification import _velocity

        under = np.maximum(rng.normal(*self.nucleation, size=count), 0.0)
        phases = np.zeros(count, dtype=np.uint8)
        if len(laws) > 1:
            phases[:] = [_velocity(u, laws[1]) >= _velocity(u, laws[0]) for u in under]
        return under, phases

    def grow(self, history, seed: SeedLike = None, *, powder_grain: float = 0.0) -> LatticeField:
        """The grains of printed layers whose melting is known, from a simulation of the pool for
        instance: ``history`` is a :class:`~morphogen.io.melting.MeltingHistory`, or the list of
        those of the successive layers, each ``layer`` above the one before. The pool, the scan
        and the ``cell`` of the model are not used: every cell melts and cools as the history
        says, each time at its own rate.

        The metal under the first layer (``layer`` under its surface) is a substrate of random
        grains, and above it there is nothing to melt but powder: without crystals, or, with
        ``powder_grain``, of random grains of that mean diameter. The box is that of the points
        that melt, with two planes of cells more at its foot; the grains near its sides lack their
        neighbours."""
        from morphogen.kernels.solidification import EMPTY, LIQUID, solidify_history

        layers = list(history) if isinstance(history, (list, tuple)) else [history]
        if not layers:
            raise ValueError("grow: one layer at least")
        if powder_grain < 0:
            raise ValueError("grow: powder grains of a positive diameter, or 0")
        a, unit = layers[0].spacing, layers[0].unit
        if any(h.unit != unit or abs(h.spacing / a - 1) > 1e-6 for h in layers):
            raise ValueError("grow: layers of the same cells")
        rise = round(self.layer / a)
        if rise < 1 or abs(self.layer / a - rise) > 1e-3:
            raise ValueError(f"grow: a layer of {self.layer:g} {unit} is not a whole number of "
                             f"cells of {a:g}")  # fmt: skip
        # the corner of the points of each layer, in cells from that of the first one
        at = (np.array([h.origin for h in layers]) - layers[0].origin) / a
        corners = np.rint(at).astype(int)
        if np.abs(at - corners).max() > 0.2:
            raise ValueError("grow: layers whose points are not on one grid")
        corners[:, 2] += rise * np.arange(len(layers))
        ends = corners + [h.shape for h in layers]
        plate = ends[0, 2] - rise  # the first plane above the substrate
        low, high = corners.min(axis=0), ends.max(axis=0)
        low[2] = min(low[2], plate) - 2
        shape, plate = tuple(int(n) for n in high - low), int(plate - low[2])
        rng, seed_info = make_rng(seed)
        laws = self.laws()
        for law in laws:  # cells per second
            law[[1, 2, 3] if self._cubic(law) else [1, 3]] /= a * METRES[unit]
        grain = np.full(shape, EMPTY, dtype=np.int32)
        grain[:, :, :plate], count = self._random_grains((*shape[:2], plate), a,
                                                         self.substrate_grain, rng)  # fmt: skip
        if powder_grain:
            powder, more = self._random_grains((*shape[:2], shape[2] - plate), a, powder_grain,
                                               rng)  # fmt: skip
            grain[:, :, plate:] = powder + count
            count += more
        angles = [random_orientations(rng, count)]
        axes = euler_to_matrix(angles[0])
        last = np.zeros(shape, dtype=np.uint8)
        for corner, h in zip(corners - low, layers, strict=True):
            order = np.argsort(h.melting, kind="stable")
            nuclei = min(rng.poisson(self.nuclei * a**3 * len(order)), len(order))
            event = np.sort(rng.choice(len(order), size=nuclei, replace=False))
            under, kinds = self._undercoolings(nuclei, laws, rng)
            angles.append(random_orientations(rng, nuclei))
            first = len(axes)
            axes = np.concatenate([axes, euler_to_matrix(angles[-1])])
            liquidus, rate = h.liquidus[order], h.cooling_rate[order].astype(float)
            # the planes of the layer, and one of the solid under them
            planes = np.s_[:, :, corner[2] - 1 : corner[2] + h.shape[2]]
            part, kept = np.ascontiguousarray(grain[planes]), np.ascontiguousarray(last[planes])
            cells = h.cells[order] + np.array([corner[0], corner[1], 1])
            solidify_history(part, kept, axes, np.ravel_multi_index(cells.T, part.shape),
                             h.melting[order], liquidus, rate, laws, event,
                             liquidus[event] + under / rate[event], kinds, first)  # fmt: skip
            lost = part == LIQUID  # no solid around it
            part[lost], kept[lost] = EMPTY, 0
            grain[planes], last[planes] = part, kept
        present, compact = np.unique(grain[grain >= 0], return_inverse=True)
        labels = np.full(shape, -1, dtype=np.int32)
        labels[grain >= 0] = compact
        phases = np.where(last > 0, last, grain >= 0).astype(np.uint8)
        attributes = {"layers": len(layers), "unmelted": float(np.mean(grain < 0))}
        if len(self.second_growth):
            attributes["second_phase"] = float(np.sum(last == 2) / max(1, np.sum(last > 0)))
        corner = np.array(layers[0].origin) + (low - 0.5) * a
        domain = Domain(tuple(float(n * a) for n in shape), origin=tuple(map(float, corner)),
                        periodic=False, unit=unit)  # fmt: skip
        return LatticeField(domain, phases, labels=labels,
                            orientations=np.concatenate(angles)[present], attributes=attributes,
                            model=self, seed=seed_info)  # fmt: skip


__all__ = ["LAWS", "METRES", "STEEL_316L", "LaserGrains"]
