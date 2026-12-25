"""The γ/γ' microstructure of nickel-based superalloys: cuboidal precipitates of γ' (Ni3Al,
ordered L1₂) coherent with the γ matrix (face-centred cubic), aligned with the cube axes of its
crystal and arrayed along them, separated by thin channels of γ; rafted after creep; with
tertiary γ' in the channels.

The γ' particles are rounded cuboids, superellipsoids ``|x/a|^p + |y/a|^p + |z/a|^p <= 1`` of
an ``exponent`` ``p`` (8: the rounded cubes of a single crystal after its heat treatment; 2:
spheres; inf: sharp cubes), their edges ``e = 2a`` drawn from a law, on the sites of a simple
cubic array of period ``P = e + w`` (``w`` the width of the γ channels), each moved by a
``disorder`` and kept at least ``min_channel`` from its neighbours (each within its cell less
half that channel on each side, its edge clipped if need be). For a perfect array the
fraction of γ' is

    f = (e / P)³ Γ(1 + 1/p)³ / Γ(1 + 3/p)

(the volume of the superellipsoid over that of its cube, 1 for sharp cubes, π/6 for spheres),
so that a ``volume_fraction`` gives the channel width ``w = e ((V_p / f)^(1/3) - 1)`` of a mean
edge, ``V_p`` that ratio, and a ``channel_width`` the fraction. The array runs along the axes of
the box in a periodic box (whole cells along each side, their period adjusted to it, at a
random place of the box), along those of the crystal (``crystal``, Bunge angles) in a box that
is not periodic.

Rafting (``rafting``): under a load along the axis ``load_axis`` at high temperature, the
cuboids coalesce into plates across the load (``N``: the rafts of alloys of negative misfit
under tension) or rods along it (``P``): the cells of the array are ``raft_length`` periods long
across or along the axis, the γ' of each cell filling it but for the channels.

Tertiary γ' (``tertiary_fraction``, ``tertiary_diameter``): spheres placed at random in the
channels, at least ``min_channel`` from the cuboids and from each other, of the phase
``tertiary_phase`` (2 by default, so that it can be told apart; 1 merges it with the γ').

The phases: 0 γ, 1 γ' (and the tertiary γ'); every label carries the orientation of the
crystal (the γ' is cube on cube with its matrix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register
from morphogen.models.particles import (
    Bodies,
    ParticleStructure,
    random_addition,
    superellipsoid_area,
)
from morphogen.orientations import euler_to_matrix
from morphogen.seeding import SeedLike, make_rng

RAFTING = ("none", "N", "P")


def cube_ratio(exponent: float) -> float:
    """The volume of the superellipsoid of an exponent over that of its circumscribed cube:
    ``Γ(1 + 1/p)³ / Γ(1 + 3/p)`` (1 for a sharp cube, π/6 for a sphere)."""
    p = float(exponent)
    if math.isinf(p):
        return 1.0
    return math.gamma(1.0 + 1.0 / p) ** 3 / math.gamma(1.0 + 3.0 / p)


@register
@dataclass(frozen=True)
class Superalloy(Model):
    """The γ/γ' microstructure of nickel-based superalloys (see
    :mod:`morphogen.models.superalloy`): rounded cuboids of γ' on the cubic array of the
    crystal of their matrix, separated by γ channels of a width, scattered in size and
    position; rafted into plates or rods along a load; tertiary γ' in the channels."""

    name = "superalloy"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {0: "gamma", 1: "gamma prime", 2: "tertiary gamma prime"}
    level_set_of_phase_1 = True
    count_label = "precipitates"
    oriented: ClassVar[bool] = True

    edge: Distribution = param(
        Constant(0.45),
        doc="The edge of the cuboids of γ' (a number or a law), e.g. 0.45 um",
        kind="distribution",
        unit="length",
    )
    volume_fraction: float | None = param(
        None, doc="The fraction of the cuboidal γ' (or channel_width)", kind="fraction"
    )
    channel_width: float | None = param(
        None,
        doc="The width of the γ channels between the cuboids (or volume_fraction)",
        unit="length",
    )
    exponent: float = param(
        8.0, doc="The exponent of the rounded cuboids (2: spheres; inf: sharp cubes)"
    )
    disorder: float = param(
        0.0,
        doc="The displacements of the cuboids along each axis, uniform within half this part "
        "of the channel width either way",
        kind="fraction",
    )
    min_channel: float = param(
        0.0, doc="The smallest distance between two particles", unit="length"
    )
    crystal: tuple[float, ...] | None = param(
        None, doc="The orientation of the crystal (Bunge angles, degrees)", kind="floats"
    )
    rafting: str = param(
        "none",
        doc="none, N (plates across the load) or P (rods along it)",
        kind="str",
    )
    load_axis: int = param(2, doc="The axis of the load of the rafting", kind="int")
    raft_length: float = param(
        4.0, doc="The length of the rafts in periods of the array (N: across the load; P: along)"
    )
    tertiary_fraction: float = param(
        0.0, doc="The fraction of the box of tertiary γ' in the channels", kind="fraction"
    )
    tertiary_diameter: Distribution = param(
        Constant(0.03),
        doc="The diameter of the tertiary γ' spheres",
        kind="distribution",
        unit="length",
    )
    tertiary_phase: int = param(
        2, doc="The phase of the tertiary γ' (1: that of the cuboids)", kind="int"
    )

    def active_phases(self) -> dict[int, str]:
        apart = self.tertiary_fraction > 0.0 and self.tertiary_phase == 2
        return dict(self.phases) if apart else {k: self.phases[k] for k in (0, 1)}

    @property
    def next_phase(self) -> int:
        """3, the tertiary γ' there or not: an option does not number the inclusions anew."""
        return max(self.phases) + 1

    def _validate(self) -> None:
        if (self.volume_fraction is None) == (self.channel_width is None):
            raise ValueError("give exactly one of volume_fraction and channel_width")
        if not self.exponent >= 2.0:
            raise ValueError(f"exponent: 2 or more (inf: sharp cubes), got {self.exponent!r}")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
            if self.volume_fraction >= cube_ratio(self.exponent):
                raise ValueError(
                    f"volume_fraction: below {cube_ratio(self.exponent):.4f}, the fraction of "
                    "touching cuboids of this exponent"
                )
        if self.channel_width is not None:
            check_positive(self.channel_width, "channel_width", allow_zero=True)
        check_positive(self.min_channel, "min_channel", allow_zero=True)
        if self.crystal is not None and len(self.crystal) != 3:
            raise ValueError("crystal: three Bunge angles")
        if self.rafting not in RAFTING:
            raise ValueError(f"rafting: one of {', '.join(RAFTING)}, got {self.rafting!r}")
        if self.load_axis not in (0, 1, 2):
            raise ValueError("load_axis: 0, 1 or 2")
        if not self.raft_length >= 1.0:
            raise ValueError("raft_length: one period or more")
        if self.tertiary_phase not in (1, 2):
            raise ValueError("tertiary_phase: 1 or 2")

    # -- the array ------------------------------------------------------------------------

    def _cell_ratio(self) -> np.ndarray:
        """The lengths of the cells of the array in periods, along the axes."""
        out = np.ones(3)
        if self.rafting == "N":
            out[[k for k in range(3) if k != self.load_axis]] = self.raft_length
        elif self.rafting == "P":
            out[self.load_axis] = self.raft_length
        return out

    def period(self) -> float:
        """The period ``P = e + w`` of the array of a mean edge ``e``."""
        e = self.edge.mean()
        if self.channel_width is not None:
            return e + self.channel_width
        r = self._cell_ratio()
        # (r_x P - w)(r_y P - w)(r_z P - w) V_p = f r_x r_y r_z P³, w = P - e: solved for P
        ratio = cube_ratio(self.exponent)
        target = self.volume_fraction * float(np.prod(r))

        def excess(P):
            w = P - e
            return float(np.prod(r * P - w)) * ratio / P**3 - target

        lo, hi = e, e * 10.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if excess(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def channel(self) -> float:
        """The width of the γ channels of a mean edge."""
        return self.period() - self.edge.mean()

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The fraction, the channel width, the period and the specific surface of the
        perfect array of the mean edge (rafts: cells of their lengths, the cuboids filling
        them but for the channels)."""
        e = self.edge.mean()
        P = self.period()
        w = P - e
        r = self._cell_ratio()
        sides = r * P - w  # the sides of the γ' of a cell
        cell = float(np.prod(r)) * P**3
        ratio = cube_ratio(self.exponent)
        f = float(np.prod(sides)) * ratio / cell
        if math.isinf(self.exponent):
            area = 2.0 * (sides[0] * sides[1] + sides[1] * sides[2] + sides[2] * sides[0])
        else:
            area = superellipsoid_area(*(0.5 * sides), self.exponent)
        out = {
            "volume_fraction": f,
            "channel_width": w,
            "period": P,
            "number_density": 1.0 / cell,
            "specific_surface": area / cell,
        }
        out["mean_free_path"] = 4.0 * (1.0 - f) / out["specific_surface"]
        if self.tertiary_fraction > 0:
            out["tertiary_fraction"] = self.tertiary_fraction
        return out

    # -- realizations ---------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> ParticleStructure:
        rng, seed_info = make_rng(seed)
        P = self.period()
        e_mean = self.edge.mean()
        w = P - e_mean
        r = self._cell_ratio()
        g = None if self.crystal is None else euler_to_matrix(self.crystal)[0]
        axes = np.eye(3) if (g is None or domain.periodic) else g.T
        if domain.periodic:  # whole cells along each side of the box
            box = np.asarray(domain.lengths, dtype=float)
            counts = np.maximum(1, np.round(box / (r * P))).astype(int)
            cell = box / counts
            idx = np.stack(
                np.meshgrid(*[np.arange(k) for k in counts], indexing="ij"), axis=-1
            ).reshape(-1, 3)
            shift = rng.random(3) * cell  # the array at a random place of the box
            sites = np.asarray(domain.lower) + np.mod((idx + 0.5) * cell + shift, box)
            if self.channel_width is not None:  # the channels kept, the fraction adjusted
                sides = cell - w
            else:  # the proportions kept: the fraction of the theory
                sides = cell * (r * P - w) / (r * P)
        else:  # the array of the crystal over the box
            cell = r * P
            shift = np.zeros(3)
            reach = float(np.linalg.norm(cell)) + float(self.edge.upper())
            half = 0.5 * float(np.linalg.norm(domain.lengths)) + reach
            m = np.ceil(half / cell).astype(int)
            idx = np.stack(
                np.meshgrid(*[np.arange(-k, k + 1) for k in m], indexing="ij"), axis=-1
            ).reshape(-1, 3)
            sites = np.asarray(domain.center) + ((idx + 0.5) * cell) @ axes.T
            sites = sites[domain.distance_to_box(sites) <= reach]
            sides = cell - w
        n = len(sites)
        edges = self.edge.sample(rng, n)
        jitter = 0.5 * float(self.disorder) * w
        # each cuboid within its cell less half the smallest channel on each side, wherever
        # its displacement takes it: no two of them come closer than min_channel
        room = cell - self.min_channel - 2.0 * jitter
        if np.any(room <= 0):
            raise ValueError("superalloy: the disorder and min_channel leave no room in the cells")
        sides_i = np.minimum(np.asarray(sides)[None, :] * (edges / e_mean)[:, None], room[None, :])
        clipped = int(
            np.sum(
                np.any(
                    np.asarray(sides)[None, :] * (edges / e_mean)[:, None] > room[None, :], axis=1
                )
            )
        )
        centres = sites + ((rng.random((n, 3)) - 0.5) * (2.0 * jitter)) @ axes.T
        code = K.BOX if math.isinf(self.exponent) else K.SUPERELLIPSOID
        params = np.empty((n, 4))
        params[:, :3] = 0.5 * sides_i
        params[:, 3] = 0.0 if math.isinf(self.exponent) else float(self.exponent)
        bodies = Bodies.single(
            centres, np.broadcast_to(axes, (n, 3, 3)).copy(), np.ones(n), code, params
        )
        parts = [bodies]
        if self.tertiary_fraction > 0:
            parts.append(self._tertiary(rng, domain, bodies))
        all_bodies = Bodies.concatenate(parts)
        if not domain.periodic:
            keep = domain.distance_to_box(all_bodies.centers) <= all_bodies.body_radii()
            all_bodies = all_bodies.subset(keep)
        crystal = (0.0, 0.0, 0.0) if self.crystal is None else tuple(self.crystal)
        summary = {
            "n_cuboids": int(np.sum(all_bodies.phases == 1))
            if len(parts) == 1 or self.tertiary_phase == 2
            else len(bodies),
            "period": P,
            "channel_width": w,
            "cell": [float(c) for c in cell],
            "offset": [float(c) for c in shift],
        }
        if clipped:
            summary["clipped"] = clipped
        if domain.periodic:
            summary["volume_fraction"] = float(bodies.volumes().sum() / domain.volume)
            if self.tertiary_fraction > 0:
                summary["tertiary_fraction"] = float(parts[1].volumes().sum() / domain.volume)
        return ParticleStructure(
            domain,
            all_bodies,
            0,
            crystal,
            np.tile(crystal, (len(all_bodies), 1)),
            model=self,
            seed=seed_info,
            metadata={"summary": summary},
        )

    def _tertiary(self, rng, domain: Domain, cuboids: Bodies) -> Bodies:
        """Spheres of tertiary γ' in the channels: random sequential addition among
        themselves, their centres drawn from points of the channels at least their radius
        and ``min_channel`` from the cuboids (the function of the cuboids, a lower bound of
        their distance)."""
        box_domain = domain if domain.periodic else domain.dilated(0.0)
        target = self.tertiary_fraction * box_domain.volume
        mean_v = math.pi * self.tertiary_diameter.moment(3) / 6.0
        d = np.empty(0)
        while True:
            more = self.tertiary_diameter.sample(rng, int(1.1 * target / mean_v) + 16)
            d = np.concatenate([d, more])
            cum = np.cumsum(math.pi * d**3 / 6.0)
            if cum[-1] >= target:
                break
        k = int(np.searchsorted(cum, target))
        d = np.sort(d[: max(k, 1)])[::-1]
        m = len(d)
        spheres = Bodies.single(
            np.zeros((m, 3)),
            np.broadcast_to(np.eye(3), (m, 3, 3)),
            np.full(m, self.tertiary_phase),
            K.SPHERE,
            np.c_[0.5 * d, 0.5 * d, 0.5 * d, np.zeros(m)],
        )
        box = np.asarray(box_domain.lengths, dtype=float)
        lower = np.asarray(box_domain.lower, dtype=float)
        cubes = ParticleStructure(box_domain, cuboids)
        reach = float(d.max()) + self.min_channel
        pool = rng.random((max(100_000, 20 * m), 3)) * box
        clearance = cubes.phase_level_sets_at(lower + pool, 2.0 * reach)[1]
        free = clearance >= 0.5 * float(d.min()) + self.min_channel
        # the part of the box where the smallest of them fits: room for a few times their volume
        if free.mean() * box_domain.volume < 3.0 * float(np.sum(math.pi * d**3 / 6.0)):
            raise ValueError(
                "superalloy: no room for the tertiary precipitates in the channels (their "
                "diameter and min_channel against the channel width, or their fraction)"
            )
        pool, clearance = pool[free], clearance[free]

        def in_channels(rng, i, k):
            ok = np.flatnonzero(clearance >= 0.5 * d[i] + self.min_channel)
            if not len(ok):
                raise ValueError(
                    "superalloy: the tertiary precipitates are too large for the channels"
                )
            return pool[ok[rng.integers(0, len(ok), k)]]

        centres = random_addition(
            spheres,
            box,
            periodic=bool(domain.periodic),
            gap=self.min_channel,
            rng=rng,
            max_attempts=10_000 * m,
            order=np.arange(m),
            candidates=in_channels,
            per_body=20_000,
        )
        spheres.centers = lower + centres
        return spheres

    def expected_count(self, domain: Domain) -> float | None:
        return domain.volume * self.theory()["number_density"]
