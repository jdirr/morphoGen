"""Ground coffee compacted in the basket of an espresso machine: a bed of irregular grains of a
bimodal law of sizes, tamped, with its fines graded towards the outlet and its grains swollen by
water.

**Grains.** Ground roasted coffee has two families of grains (laser diffraction of espresso
grinds): coarse grains, the "boulders" broken until they pass the gap of the burrs, whose
volume distribution peaks near 300 to 400 um, and fines, the fragments of the cell walls,
smaller than 100 um, whose peak lies at 25 to 50 um, the size of the cells (Cameron et al.
2020, Fig. 2; Mo et al. 2023, Table 1: 27.5 % and 29.2 % of the volume below 100 um for two
espresso grinds, Sauter diameters of 81 and 90 um). The bed takes two laws of equivalent
diameters (``coarse_diameter``, ``fines_diameter``, by number) and the share of the fines in
the volume of the grains (``fines_fraction``). The grains are ``irregular`` (the default):
convex polyhedra, the hulls of ``vertices`` random points of the surface of an ellipsoid of
relative axes ``(1, u, v)``, ``u`` and ``v`` uniform between ``flatness`` and 1, of
``prototypes`` shapes drawn once per realization, each grain one of them turned at random; or
``sphere``.

**Tamping.** The solid fraction of the dry bed follows the compaction law of Kawakita &
Lüdde (1971) of the poured bed under the tamping pressure ``P``: the volume of the bed falls
by ``C = a b P / (1 + b P)`` of that of the poured bed, so that its solid fraction is
``phi = phi_0 / (1 - C)``, ``phi_0`` (``loose_fraction``) that of the poured bed; ``a`` is
the largest relative fall of the volume, ``1 / b`` the pressure of half of it. A
``solid_fraction`` replaces the law. The coarse grains are packed to their share of the
fraction by hard-particle Monte Carlo (:func:`morphogen.models.particles.pack`); the fines
are then added one after another (random sequential addition) in the voids between them,
each where it overlaps no grain.

**Fines migration.** The fines carried by the water towards the filter (Ellero & Navarini
2019) are graded along the axis of the puck, the third axis of the box, from its upper face
(the inlet of the water) to its lower one (the outlet): each fine draws its height from the
density ``exp(-lambda t)``, ``t`` from 0 at the outlet to 1 at the inlet, ``lambda = ln R``
for a ratio ``R`` (``migration``) of the number density of the fines at the outlet over that
at the inlet (1: uniform), and its trial positions stay within an eighth of the puck of that
height, so that the fines keep their profile where they crowd. A fine that finds no room
there is placed where there is room (``fines_off_profile`` in the summary). In a periodic box
the lower face of the puck meets the upper face of the next period.

**Swelling.** Water swells the grains: each is scaled about its centre by ``1 + s``
(``swelling``, the relative increase of the diameters), at fixed positions in the confined
bed, so that the grains in contact overlap, the flattening of their contacts. The solid
fraction rises towards ``phi (1 + s)^3``, less the overlaps. The swelling measured by laser
diffraction is about 15 % of the diameter, reached within four minutes (Hargarten, Kuhn &
Briesen 2020); other measurements saw none within ten minutes (Maille et al. 2021), and the
simulations of Mo et al. (2022) take up to 8 %: the default is the dry bed.

The grains are the phase 1 (each a label; the fines and the coarse grains told apart by
``grain_shapes``, an index into ``shape_names``), the pores the phase 0. The lengths are in
micrometres by default (the laws of sizes), the pressures in kilopascals.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import ConvexHull

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution, TruncatedNormal
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.granular import GranularAssembly, _images_in, _scaled
from morphogen.models.particles import (
    Bodies,
    PolyhedronTable,
    pack,
    random_rotations,
)
from morphogen.seeding import SeedLike, make_rng

GRAIN_SHAPES = ("irregular", "sphere")
#: The classes of the grains (the names of ``grain_shapes``)
CLASSES = ("coarse", "fines")
#: The trials of a fine at the positions of the profile, then anywhere
TRIALS, FALLBACK = 400, 4000
#: The share of the fines that may be missing before the realization is refused
MISSING = 0.02


# -- compaction -----------------------------------------------------------------------------------


def kawakita_compaction(pressure, a: float, b: float):
    """The relative fall of the volume of a powder under the pressure ``P`` (Kawakita & Lüdde
    1971): ``C = a b P / (1 + b P)``."""
    p = np.asarray(pressure, dtype=float)
    return a * b * p / (1.0 + b * p)


def kawakita_fraction(pressure, loose_fraction: float, a: float, b: float):
    """The solid fraction of a bed poured at ``loose_fraction`` and pressed at ``P``:
    ``phi_0 / (1 - C(P))``."""
    return loose_fraction / (1.0 - kawakita_compaction(pressure, a, b))


def kawakita_pressure(fraction, loose_fraction: float, a: float, b: float):
    """The pressure that presses a bed poured at ``loose_fraction`` to ``fraction``: the
    inverse of :func:`kawakita_fraction`, ``P = C / (b (a - C))``, ``C = 1 - phi_0 / phi``
    (inf at and beyond ``phi_0 / (1 - a)``)."""
    c = 1.0 - loose_fraction / np.asarray(fraction, dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(c < a, c / (b * np.maximum(a - c, 0.0)), np.inf)


# -- irregular grains -----------------------------------------------------------------------------


def hull_centroid(vertices) -> tuple[np.ndarray, float, float]:
    """The centroid, volume and area of the convex hull of points (its tetrahedra from an
    inner point)."""
    v = np.asarray(vertices, dtype=float)
    hull = ConvexHull(v)
    inner = v[hull.vertices].mean(axis=0)
    tri = v[hull.simplices]
    vol = np.abs(np.einsum("ij,ij->i", tri[:, 0] - inner,
                           np.cross(tri[:, 1] - inner, tri[:, 2] - inner))) / 6.0  # fmt: skip
    centres = (tri.sum(axis=1) + inner) / 4.0
    return (vol[:, None] * centres).sum(axis=0) / vol.sum(), float(hull.volume), float(hull.area)


def irregular_prototypes(rng, count: int, vertices: int, flatness: float) -> list[np.ndarray]:
    """``count`` convex polyhedra: the hulls of ``vertices`` points uniform on the surface of
    the unit sphere stretched to the relative axes ``(1, u, v)`` (``u``, ``v`` uniform in
    ``[flatness, 1]``), centred on their centroids and scaled to a unit volume."""
    out = []
    for _ in range(int(count)):
        axes = np.array([1.0, *rng.uniform(flatness, 1.0, 2)])
        p = rng.normal(size=(int(vertices), 3))
        p = p / np.linalg.norm(p, axis=1)[:, None] * axes
        centre, volume, _ = hull_centroid(p)
        out.append((p - centre) / np.cbrt(volume))
    return out


@functools.lru_cache(maxsize=16)
def mean_surface_ratio(vertices: int, flatness: float, n: int = 2000) -> float:
    """The mean, over the law of the irregular grains, of the area of a grain over that of the
    sphere of its volume (the inverse of its sphericity): ``n`` hulls of a fixed seed."""
    rng = np.random.default_rng(1729)
    sphere = math.pi ** (1.0 / 3.0) * 6.0 ** (2.0 / 3.0)  # the area of the sphere of volume 1
    areas = [hull_centroid(p)[2] for p in irregular_prototypes(rng, n, vertices, flatness)]
    return float(np.mean(areas) / sphere)


# -- the structure --------------------------------------------------------------------------------


@register_kind
class CoffeeBedStructure(GranularAssembly):
    """A bed of ground coffee (see :mod:`morphogen.models.coffee`): its grains (phase 1), coarse
    or fines (``grain_shapes``: 0 the coarse grains, 1 the fines), in the pores (phase 0),
    with the measures of the bed: its porosity, the profile of its fines along the axis of
    the puck, its specific surface."""

    kind = "coffee_bed"

    @property
    def fines(self) -> np.ndarray:
        """Whether each grain is a fine."""
        return self.grain_shapes == 1

    def porosity(self, shape=None, *, voxel_size=None) -> float:
        """The share of the voxels of the box outside the grains (the overlaps of swollen grains
        counted once); by default on voxels a quarter of the smallest grain across (at most 256
        along the longest edge)."""
        if shape is None and voxel_size is None:
            d = self.equivalent_diameters()
            voxel_size = 0.25 * float(d.min()) if len(d) else float(self.domain.lengths.min())
            voxel_size = max(voxel_size, float(self.domain.lengths.max()) / 256.0)
        image = self.voxelize(shape, voxel_size=voxel_size)
        return float(np.mean(image.data == 0))

    def fines_profile(self, bands: int = 8) -> np.ndarray:
        """The volume of the fines whose centres lie in each of ``bands`` slabs across the axis
        of the puck (the third axis, from its lower face, the outlet), over its mean: 1 in
        every band for fines spread evenly."""
        z = (self.bodies.centers[:, 2] - self.domain.lower[2]) / self.domain.lengths[2]
        f = self.fines & (z >= 0.0) & (z < 1.0)
        k = np.minimum((z[f] * bands).astype(np.int64), bands - 1)
        v = np.bincount(k, self.grain_volumes[f], minlength=bands)
        total = v.sum()
        return v * bands / total if total > 0 else np.zeros(bands)

    def grain_areas(self) -> np.ndarray:
        """The surface area of each grain (exact: polyhedra and spheres)."""
        b = self.bodies
        out = np.empty(len(b))
        sphere = b.codes == K.SPHERE
        out[sphere] = 4.0 * math.pi * b.params[sphere, 0] ** 2
        poly = np.flatnonzero(~sphere)
        if len(poly):
            unit = np.array(
                [hull_centroid(b.table.polyhedron(k)[0])[2] for k in range(len(b.table.vstart))]
            )
            out[poly] = unit[b.poly[poly]] * b.params[poly, 0] ** 2
        return out

    def specific_surface(self) -> float:
        """The area of the grains per unit volume of the box (exact for grains that do not
        overlap: a dry bed; the voxels measure the swollen ones,
        :func:`morphogen.analysis.surface.specific_surface`)."""
        return float(self.grain_areas().sum() / self.domain.volume)

    def describe(self, contact_gap: float = 0.02) -> dict:
        """The numbers and fractions of the coarse grains and of the fines, and the share of
        the fines in the lower half of the puck."""
        fines = self.fines
        v = self.domain.volume
        z = (self.bodies.centers[:, 2] - self.domain.lower[2]) / self.domain.lengths[2]
        total = self.grain_volumes[fines].sum()
        lower = self.grain_volumes[fines & (z < 0.5)].sum()
        return {
            "n_grains": self.n_bodies,
            "n_coarse": int(np.count_nonzero(~fines)),
            "n_fines": int(np.count_nonzero(fines)),
            "solid_fraction": float(self.grain_volumes.sum() / v),
            "coarse_fraction": float(self.grain_volumes[~fines].sum() / v),
            "fines_fraction": float(total / v),
            "fines_lower_half": float(lower / total) if total > 0 else math.nan,
        }


# -- the model ------------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class CoffeeBed(Model):
    """A bed of ground coffee in the basket of an espresso machine (see
    :mod:`morphogen.models.coffee`): irregular coarse grains and fines of a bimodal law of
    sizes, tamped to the solid fraction of Kawakita's law, the fines graded towards the
    outlet, the grains swollen by water."""

    name = "coffee_bed"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "grains"}
    count_label = "grains"
    oriented: ClassVar[bool] = True

    coarse_diameter: Distribution = param(
        TruncatedNormal(350.0, 100.0, 100.0, 600.0),
        doc="The equivalent diameters of the coarse grains (by number; um): the volume "
        "distribution of espresso grinds peaks near 300 to 400 um (Cameron et al. 2020)",
        kind="distribution",
        unit="length",
    )
    fines_diameter: Distribution = param(
        TruncatedNormal(40.0, 15.0, 10.0, 100.0),
        doc="The equivalent diameters of the fines (by number; um): fragments of the cell "
        "walls, below 100 um, their peak at 25 to 50 um (Mo et al. 2023)",
        kind="distribution",
        unit="length",
    )
    fines_fraction: float = param(
        0.28,
        doc="The share of the fines in the volume of the grains (27.5 and 29.2 % below 100 um "
        "for two espresso grinds, Mo et al. 2023)",
        kind="fraction",
    )
    grain_shape: str = param(
        "irregular",
        doc="irregular (random convex polyhedra) or sphere",
        kind="str",
    )
    prototypes: int = param(
        24, doc="irregular: the number of shapes of polyhedra of a realization", kind="int"
    )
    vertices: int = param(
        20, doc="irregular: the random points on the surface of each shape", kind="int"
    )
    flatness: float = param(
        0.6,
        doc="irregular: the smallest relative axis of the ellipsoids of the shapes (an assumption)",
        kind="fraction",
    )
    solid_fraction: float | None = param(
        None,
        doc="The solid fraction of the dry bed, instead of the compaction law",
        kind="fraction",
    )
    tamping_pressure: float = param(
        37.0,
        doc="The tamping pressure (kPa): 98 N (Cameron et al. 2020) over a basket of 58 mm",
        unit="kPa",
    )
    loose_fraction: float = param(
        0.4,
        doc="The solid fraction of the poured bed before tamping (an assumption)",
        kind="fraction",
    )
    kawakita_a: float = param(
        0.35,
        doc="Kawakita's a: the largest relative fall of the volume of the bed (an assumption)",
        kind="fraction",
    )
    kawakita_b: float = param(
        0.05,
        doc="Kawakita's b (1/kPa): the inverse of the pressure of half the fall (an assumption)",
        unit="1/kPa",
    )
    migration: float = param(
        1.0,
        doc="The number density of the fines at the outlet (lower face) over that at the "
        "inlet (upper face), an exponential profile along z; 1: spread evenly",
    )
    swelling: float = param(
        0.0,
        doc="The relative increase of the diameters of the grains wetted by water (about 0.15 "
        "after Hargarten et al. 2020; 0: the dry bed)",
        kind="fraction",
    )
    sweeps: int = param(
        10_000, doc="The largest number of Monte Carlo sweeps of the coarse grains", kind="int"
    )

    def _validate(self) -> None:
        if self.grain_shape not in GRAIN_SHAPES:
            raise ValueError(
                f"grain_shape: one of {', '.join(GRAIN_SHAPES)}, got {self.grain_shape!r}"
            )
        if not 0.0 <= self.fines_fraction < 1.0:
            raise ValueError(f"fines_fraction: in [0, 1), got {self.fines_fraction!r}")
        if self.prototypes < 1:
            raise ValueError("prototypes: 1 or more")
        if self.vertices < 8:
            raise ValueError("vertices: 8 or more")
        if not 0.0 < self.flatness <= 1.0:
            raise ValueError(f"flatness: in (0, 1], got {self.flatness!r}")
        if self.solid_fraction is not None:
            check_fraction(self.solid_fraction, "solid_fraction")
        check_positive(self.tamping_pressure, "tamping_pressure", allow_zero=True)
        check_fraction(self.loose_fraction, "loose_fraction")
        if not 0.0 <= self.kawakita_a < 1.0 - self.loose_fraction:
            raise ValueError(
                "kawakita_a: in [0, 1 - loose_fraction): the bed cannot be denser than its "
                f"grains, got {self.kawakita_a!r}"
            )
        check_positive(self.kawakita_b, "kawakita_b", allow_zero=True)
        if not self.migration >= 1.0:
            raise ValueError(f"migration: 1 or more (fines denser at the outlet), got "
                             f"{self.migration!r}")  # fmt: skip
        if not 0.0 <= self.swelling < 1.0:
            raise ValueError(f"swelling: in [0, 1), got {self.swelling!r}")
        if self.sweeps < 1:
            raise ValueError("sweeps: 1 or more")

    # -- closed forms ---------------------------------------------------------------------

    def fraction(self) -> float:
        """The solid fraction of the dry bed: given, or Kawakita's law at the tamping
        pressure."""
        if self.solid_fraction is not None:
            return float(self.solid_fraction)
        return float(
            kawakita_fraction(
                self.tamping_pressure, self.loose_fraction, self.kawakita_a, self.kawakita_b
            )
        )

    def _mean_volume(self, law: Distribution) -> float:
        return math.pi * law.moment(3) / 6.0

    def expected_count(self, domain: Domain) -> float:
        phi = self.fraction()
        w = self.fines_fraction
        return (
            phi
            * domain.volume
            * (
                (1.0 - w) / self._mean_volume(self.coarse_diameter)
                + w / self._mean_volume(self.fines_diameter)
            )
        )

    def surface_ratio(self) -> float:
        """The mean area of a grain over that of the sphere of its volume (1 for spheres)."""
        if self.grain_shape == "sphere":
            return 1.0
        return mean_surface_ratio(int(self.vertices), round(float(self.flatness), 12))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The solid fraction of the dry bed (Kawakita's law, or given) and its porosity; the
        fractions of the coarse grains and of the fines; the upper bound of the solid
        fraction of the swollen grains, ``phi (1 + s)^3``; the share of the fines in the lower
        half of the puck, ``sqrt(R) / (1 + sqrt(R))``; the specific surface of the dry grains
        ``S_V = 6 phi psi sum_i w_i E_i[d^2] / E_i[d^3]`` (``psi`` the mean area of a grain
        over that of its sphere), the Sauter diameter of the grains ``6 phi / S_V`` and the
        permeability of Kozeny and Carman ``(1 - phi)^3 / (5 S_V^2)``."""
        phi = self.fraction()
        w = self.fines_fraction
        out = {
            "solid_fraction": phi,
            "porosity": 1.0 - phi,
            "coarse_fraction": (1.0 - w) * phi,
            "fines_fraction": w * phi,
            "swollen_fraction": min(1.0, phi * (1.0 + self.swelling) ** 3),
            "fines_lower_half": math.sqrt(self.migration) / (1.0 + math.sqrt(self.migration)),
        }
        if self.solid_fraction is None:
            out["compaction"] = float(
                kawakita_compaction(self.tamping_pressure, self.kawakita_a, self.kawakita_b)
            )
        sphere = (
            6.0
            * phi
            * (
                (1.0 - w) * self.coarse_diameter.moment(2) / self.coarse_diameter.moment(3)
                + (w * self.fines_diameter.moment(2) / self.fines_diameter.moment(3) if w else 0.0)
            )
        )
        s_v = sphere * self.surface_ratio()
        out["specific_surface"] = s_v
        out["sauter_diameter"] = 6.0 * phi / sphere
        out["kozeny_carman"] = (1.0 - phi) ** 3 / (5.0 * s_v**2)
        if domain is not None:
            out["expected_count"] = self.expected_count(domain)
        return out

    # -- realizations ---------------------------------------------------------------------

    def _diameters(self, rng, law: Distribution, volume: float) -> np.ndarray:
        """Diameters drawn from ``law`` until their spheres fill ``volume`` (the last kept
        when it brings the sum nearer)."""
        if volume <= 0.0:
            return np.zeros(0)
        mean_v = self._mean_volume(law)
        d = np.empty(0)
        while True:
            d = np.concatenate([d, law.sample(rng, int(1.1 * volume / mean_v) + 16)])
            cum = np.cumsum(math.pi * d**3 / 6.0)
            if cum[-1] >= volume:
                break
        k = int(np.searchsorted(cum, volume))
        n = k + 1 if k == 0 or cum[k] - volume <= volume - cum[k - 1] else k
        return d[:n]

    def _bodies(self, rng, diameters, table: PolyhedronTable) -> Bodies:
        n = len(diameters)
        rot = random_rotations(rng, n)
        if self.grain_shape == "sphere":
            params = np.zeros((n, 4))
            params[:, 0] = 0.5 * diameters
            return Bodies.single(np.zeros((n, 3)), rot, np.ones(n), K.SPHERE, params, -1, table)
        # unit-volume prototypes: the scale of a grain is the edge of the cube of its volume
        poly = rng.integers(0, len(table.vstart), n)
        s = np.cbrt(math.pi * diameters**3 / 6.0)
        params = np.zeros((n, 4))
        params[:, :3] = s[:, None]
        return Bodies.single(np.zeros((n, 3)), rot, np.ones(n), K.POLYHEDRON, params, poly, table)

    def generate(self, domain: Domain, seed: SeedLike = None) -> CoffeeBedStructure:
        rng, seed_info = make_rng(seed)
        box = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        volume = float(np.prod(box))
        phi = self.fraction()
        w = self.fines_fraction
        coarse_d = np.sort(self._diameters(rng, self.coarse_diameter, (1 - w) * phi * volume))
        fines_d = np.sort(self._diameters(rng, self.fines_diameter, w * phi * volume))
        coarse_d, fines_d = coarse_d[::-1], fines_d[::-1]
        if self.grain_shape == "irregular":
            protos = irregular_prototypes(rng, self.prototypes, self.vertices, self.flatness)
            table = PolyhedronTable.build(protos, [f"grain_{k}" for k in range(len(protos))])
        else:
            table = PolyhedronTable()
        coarse = self._bodies(rng, coarse_d, table)
        fines = self._bodies(rng, fines_d, table)
        summary: dict = {"target_fraction": phi}
        # the coarse grains packed to their share of the fraction
        if len(coarse):
            brad = coarse.body_radii()
            if np.any(box < 4.5 * float(brad.max())):
                raise ValueError(
                    "coffee_bed: the box must span 4.5 bounding radii of the largest coarse "
                    f"grain ({4.5 * float(brad.max()):.4g}); enlarge it or bound the law of "
                    "the coarse grains"
                )
            pos, rot, scale, done = pack(coarse, box, rng=rng, sweeps=self.sweeps, turn=0.2)
            summary["sweeps"] = done
            summary["smallest_scale"] = float(scale.min())
            coarse = _scaled(coarse, scale)
            coarse.centers = np.mod(pos, box)
            coarse.rotations = rot
            coarse_v = math.pi * coarse_d**3 / 6.0 * scale**3
        else:
            coarse_v = np.zeros(0)
        bodies = Bodies.concatenate([coarse, fines])
        bodies.table = table
        n_c, n = len(coarse), len(coarse) + len(fines)
        fines_v = math.pi * fines_d**3 / 6.0
        placed = np.ones(n, dtype=bool)
        if len(fines):
            pos = np.zeros((n, 3))
            pos[:n_c] = coarse.centers
            placed, moved = self._fill(rng, bodies, pos, box, n_c)
            bodies.centers = np.where(placed[:, None], pos, 0.0)
            missing = int(np.count_nonzero(~placed))
            summary["fines_missing"] = missing
            summary["fines_off_profile"] = moved
            if missing > MISSING * len(fines):
                raise ValueError(
                    f"coffee_bed: {missing} of {len(fines)} fines found no room between the "
                    "coarse grains; lower the solid fraction, the share of the fines or their "
                    "migration"
                )
        volumes = np.concatenate([coarse_v, fines_v])
        kind = np.concatenate([np.zeros(n_c, dtype=np.int64), np.ones(n - n_c, dtype=np.int64)])
        bodies, volumes, kind = bodies.subset(placed), volumes[placed], kind[placed]
        bodies.table = table
        summary["dry_fraction"] = float(volumes.sum() / volume)
        if self.swelling > 0.0 and len(bodies):
            bodies = _scaled(bodies, np.full(len(bodies), 1.0 + self.swelling))
            volumes = volumes * (1.0 + self.swelling) ** 3
        bodies.centers = lower + bodies.centers
        packed = CoffeeBedStructure(
            Domain(size=tuple(box), origin=tuple(lower), periodic=True),
            bodies,
            volumes,
            kind,
            list(CLASSES),
        )
        summary.update(packed.describe())
        if not domain.periodic:  # the window: the grains and their images that meet it
            bodies, volumes, kind = _images_in(packed, domain)
        out = CoffeeBedStructure(
            domain, bodies, volumes, kind, list(CLASSES), model=self, seed=seed_info
        )
        out.metadata["summary"] = summary
        return out

    def _fill(self, rng, bodies: Bodies, pos: np.ndarray, box, n_coarse: int) -> tuple:
        """The fines added among the coarse grains (:func:`morphogen.kernels.convex.fill_voids`),
        the largest first: their centres in ``pos``; whether each grain is placed, and the
        number of fines placed off the profile of the migration."""
        n = len(bodies)
        brad = bodies.body_radii()
        r_f = float(brad[n_coarse:].max())
        r_c = float(brad[:n_coarse].max()) if n_coarse else r_f
        ncb = np.maximum(1, np.floor(box / (r_c + r_f + 1e-12))).astype(np.int64)
        hb = box / ncb
        headb = np.full(int(np.prod(ncb)), -1, dtype=np.int64)
        nxtb = np.full(n, -1, dtype=np.int64)
        K._build_cells(pos, n_coarse, np.zeros(3), hb, ncb, True, headb, nxtb)
        ncs = np.maximum(1, np.floor(box / (2.0 * r_f + 1e-12))).astype(np.int64)
        while np.prod(ncs) > 2**24:
            ncs = np.maximum(1, ncs // 2)
        hs = box / ncs
        heads = np.full(int(np.prod(ncs)), -1, dtype=np.int64)
        nxts = np.full(n, -1, dtype=np.int64)
        order = n_coarse + np.argsort(-brad[n_coarse:], kind="stable")
        home = np.full(n, -1, dtype=np.int64)
        _, moved = K.fill_voids(
            pos,
            bodies.rotations,
            np.ones(n),
            brad,
            *bodies.kernel_args(),
            box,
            order.astype(np.int64),
            hb,
            ncb,
            headb,
            nxtb,
            hs,
            ncs,
            heads,
            nxts,
            math.log(self.migration),
            TRIALS,
            FALLBACK,
            np.zeros((0, 3)),
            np.zeros((0, 4)),
            np.zeros(1, dtype=np.int64),
            0.0,
            home,
            int(MISSING * (n - n_coarse)),
            int(rng.integers(0, 2**31 - 1)),
            *bodies.table.kernel_args()[:3],
        )
        return np.isfinite(pos[:, 0]), int(moved)
