"""Discrete assemblies: packings of grains of convex shapes — spheres, spheroids and ellipsoids,
rounded or sharp cuboids, cylinders, plates and rods, lenses, the Platonic solids and other
polyhedra — or of arms joined at their middles — jacks (the six arms of the knucklebones of the
game of jacks, three orthogonal capsules) and tetrapods (four arms along the directions of a
tetrahedron, the armour units of breakwaters) — of a law of equivalent diameters and of a
mixture of shapes, with their contacts, coordination, fabric and order. Each shape of a mixture
may have a law of diameters of its own and a share in volume instead of in number (large
platelets and fine carbon black in a polymer, coarse and fine powders): the volume of each is
then that share of the fraction, in every realization.

Packings (``packing``): ``random`` (random sequential addition, the grains placed one after
another where they overlap none: loose, up to the jamming of the addition near 0.38 for
spheres); ``dense`` (hard-particle Monte Carlo: placed small, then moved, turned and grown to
their sizes as their neighbours leave them room, :func:`morphogen.models.particles.pack`; up
to the jamming of the grains, near 0.55 for spheres, their sizes then those they reached);
``lattice`` (on the sites of a ``cubic``, ``bcc``, ``fcc`` or ``hexagonal`` lattice of the
spacing of the fraction, each moved by up to half the ``disorder`` times the side of the
cells, none overlapping: ordered packings, the face-centred cubic one of spheres at contact
for 0.7405). Orientations (``orientation``): ``random``, or ``aligned`` (the axes of every
grain those of the box, kept by the packing: flat grains stacked, elongated grains
parallel). The box is periodic; a box that is not periodic is a window of the periodic
packing, its grains cut by its faces.

Measures: the volume fraction (the exact volumes of the grains: of a jack of span ``L`` and
arms of radius ``r = ρ L / 2``, half length of their cylinders ``h = L/2 - r``, ``3 (2π r² h +
4π r³ / 3) - 16 r³ + 8 (2 - √2) r³`` — three capsules, less their pairwise intersections, the
bicylinders of Steinmetz ``16 r³ / 3``, plus their triple one ``8 (2 - √2) r³``; of a tetrapod
by Monte Carlo), the contacts (pairs of grains closer than ``contact_gap`` times the mean
equivalent diameter, their distances exact by GJK), the mean coordination number ``Z = 2
N_c / N`` (isostatic for frictionless jammed packings at ``Z = 2f``: 6 for spheres, 12 for
grains of six degrees of freedom), the fabric tensor ``F = <n ⊗ n>`` of the unit vectors
between the centres of the grains in contact (Satake 1982; Oda 1982; isotropic: ``I / 3``) and
the nematic order of the third axes of the grains, the largest eigenvalue of ``Q = <(3 u ⊗ u -
I) / 2>`` (0 for isotropic axes, 1 for aligned ones).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution, distribution_from_config
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.particles import (
    PARTICLE_SHAPES,
    POLYHEDRA,
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    pack,
    random_addition,
    random_rotations,
    shape_spec,
)
from morphogen.models.precipitates import LATTICES, lattice_sites
from morphogen.seeding import SeedLike, make_rng

ARMED = ("jack", "tetrapod")
GRAIN_SHAPES = (*PARTICLE_SHAPES, *ARMED)
PACKINGS = ("random", "dense", "lattice")
ORIENTATIONS = ("random", "aligned")

#: The volume fractions of the maximally random jammed packings: of spheres (Torquato,
#: Truskett & Debenedetti 2000) and of the Platonic solids (Jiao & Torquato 2011)
MRJ = {
    "sphere": 0.64,
    "tetrahedron": 0.763,
    "cube": 0.770,
    "octahedron": 0.697,
    "dodecahedron": 0.716,
    "icosahedron": 0.707,
}
#: The densest known packings: of spheres (Hales 2005), of tetrahedra (Chen, Engel & Glotzer
#: 2010), of octahedra (Minkowski 1904), of dodecahedra and icosahedra (lattices, Betke &
#: Henk 2000); cubes fill space
DENSEST = {
    "sphere": math.pi / math.sqrt(18.0),
    "tetrahedron": 4000.0 / 4671.0,
    "cube": 1.0,
    "octahedron": 18.0 / 19.0,
    "dodecahedron": (5.0 + math.sqrt(5.0)) / 8.0,
    "icosahedron": 0.8363574,
}
#: The default volume fractions of the packings
DEFAULT_FRACTION = {"random": 0.3, "dense": 0.55, "lattice": 0.5}


# -- grains of arms -----------------------------------------------------------------------------


def arm_directions(name: str) -> np.ndarray:
    """The unit directions of the arms of a grain: the three axes of a jack (each a capsule
    through the centre), the four directions of a tetrapod (each a capsule from the centre)."""
    if name == "jack":
        return np.eye(3)
    v = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    return v / math.sqrt(3.0)


def arm_template(name: str, arm_ratio: float) -> list[dict]:
    """The capsules of a grain of arms of span 1 (a jack: from tip to tip; a tetrapod: twice
    the reach of its arms from the centre), their radius ``arm_ratio / 2``."""
    r = 0.5 * float(arm_ratio)
    out = []
    for u in arm_directions(name):
        helper = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(helper, u)
        e1 /= np.linalg.norm(e1)
        frame = np.stack([e1, np.cross(u, e1), u], axis=1)
        if name == "jack":  # through the centre, tip to tip
            out.append({"code": K.CAPSULE, "params": (r, r, 0.5 - r, 0.0), "axes": frame})
        else:  # from the centre to the tip
            half = 0.5 * (0.5 - r)
            out.append(
                {"code": K.CAPSULE, "params": (r, r, half, 0.0), "offset": half * u, "axes": frame}
            )
    return out


def jack_volume(arm_ratio: float) -> float:
    """The volume of a jack of span 1 (see the module)."""
    r = 0.5 * float(arm_ratio)
    h = 0.5 - r
    capsule = 2.0 * math.pi * r * r * h + 4.0 * math.pi * r**3 / 3.0
    return 3.0 * capsule - 16.0 * r**3 + 8.0 * (2.0 - math.sqrt(2.0)) * r**3


@functools.lru_cache(maxsize=32)
def tetrapod_volume(arm_ratio: float, n: int = 4_000_000) -> float:
    """The volume of a tetrapod of span 1, by Monte Carlo (``n`` points of a fixed seed in
    the cube about it: within a few 1e-4 of it)."""
    r = 0.5 * float(arm_ratio)
    reach = 0.5 - r
    rng = np.random.default_rng(1729)
    dirs = arm_directions("tetrapod")
    inside = 0
    step = 500_000
    for k0 in range(0, n, step):
        p = rng.random((min(step, n - k0), 3)) - 0.5
        hit = np.zeros(len(p), dtype=bool)
        for u in dirs:
            t = np.clip(p @ u, 0.0, reach)
            hit |= np.sum((p - t[:, None] * u) ** 2, axis=1) <= r * r
        inside += int(hit.sum())
    return inside / n


# -- shapes of grains ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrainShape:
    """A shape of grains: a convex shape (:func:`morphogen.models.particles.shape_spec`) or
    a grain of arms (``jack``, ``tetrapod``) of an ``arm_ratio`` (the diameter of its arms
    over its span)."""

    name: str
    aspect_ratio: float | None = None
    axes: tuple | None = None
    exponent: float | None = None
    arm_ratio: float = 0.2

    def spec(self):
        if self.name in ARMED:
            return None
        return shape_spec(
            self.name,
            aspect_ratio=self.aspect_ratio,
            axes=self.axes,
            exponent=math.inf if self.exponent is None else self.exponent,
        )

    def unit_volume(self) -> float:
        """The volume at the unit scale (span 1 for the grains of arms)."""
        if self.name == "jack":
            return jack_volume(self.arm_ratio)
        if self.name == "tetrapod":
            return tetrapod_volume(round(float(self.arm_ratio), 12))
        return self.spec().unit_volume()

    def scales(self, diameters) -> np.ndarray:
        """The scales of grains of equivalent diameters ``d``: ``s³ V₁ = π d³ / 6``."""
        d = np.asarray(diameters, dtype=float)
        return np.cbrt(math.pi * d**3 / (6.0 * self.unit_volume()))

    @property
    def polyhedron(self) -> str | None:
        spec = self.spec()
        return None if spec is None else spec.polyhedron

    def bodies(self, diameters, rotations, table: PolyhedronTable, names: list) -> Bodies:
        n = len(diameters)
        s = self.scales(diameters)
        if self.name in ARMED:
            return Bodies.clumps(
                np.zeros((n, 3)),
                rotations,
                np.ones(n),
                arm_template(self.name, self.arm_ratio),
                table,
                scales=s,
            )
        spec = self.spec()
        params = np.empty((n, 4))
        params[:, :3] = s[:, None] * np.asarray(spec.base[:3], dtype=float)
        params[:, 3] = spec.base[3]
        poly = names.index(spec.polyhedron) if spec.polyhedron is not None else -1
        return Bodies.single(
            np.zeros((n, 3)), rotations, np.ones(n), spec.code, params, poly, table
        )


#: The keys of an entry of a ``mixture``
_MIXTURE_KEYS = (
    "shape",
    "share",
    "volume_share",
    "diameter",
    "aspect_ratio",
    "axes",
    "exponent",
    "arm_ratio",
)


def _mixture_entries(model) -> list[dict]:
    """The entries of the mixture of a model, their keys checked."""
    out = []
    for k, cfg in enumerate(model.mixture):
        cfg = dict(cfg)
        unknown = set(cfg) - set(_MIXTURE_KEYS)
        if unknown:
            raise ValueError(f"mixture[{k}]: unknown keys {sorted(unknown)}")
        if "shape" not in cfg:
            raise ValueError(f"mixture[{k}]: give its shape")
        out.append(cfg)
    by_volume = [cfg.get("volume_share") is not None for cfg in out]
    if any(by_volume):
        if not all(by_volume) or any(cfg.get("share") is not None for cfg in out):
            raise ValueError("mixture: give the volume_share of every shape, or of none")
    return out


def grain_shapes(model) -> list[tuple[GrainShape, float]]:
    """The shapes of the grains of a model and their shares in number."""
    if not model.mixture:
        return [
            (
                GrainShape(
                    model.shape,
                    model.aspect_ratio,
                    None if model.axes is None else tuple(model.axes),
                    model.exponent,
                    model.arm_ratio,
                ),
                1.0,
            )
        ]
    out = []
    for cfg, law in zip(_mixture_entries(model), _grain_diameters(model), strict=True):
        axes = cfg.get("axes")
        if cfg.get("volume_share") is not None:  # the volume over that of a grain
            share = float(cfg["volume_share"]) / law.moment(3)
        else:
            share = 1.0 if cfg.get("share") is None else float(cfg["share"])
        out.append(
            (
                GrainShape(
                    str(cfg["shape"]),
                    cfg.get("aspect_ratio"),
                    None if axes is None else tuple(float(v) for v in axes),
                    cfg.get("exponent"),
                    float(cfg.get("arm_ratio", model.arm_ratio)),
                ),
                share,
            )
        )
    return out


def _grain_diameters(model) -> list[Distribution]:
    """The law of the equivalent diameters of each shape of a model."""
    if not model.mixture:
        return [model.diameter]
    laws = []
    for k, cfg in enumerate(_mixture_entries(model)):
        own = cfg.get("diameter")
        name = f"mixture[{k}].diameter"
        laws.append(model.diameter if own is None else distribution_from_config(own, name))
    return laws


# -- the structure ------------------------------------------------------------------------------


@register_kind
class GranularAssembly(ParticleStructure):
    """Grains (phase 1) in the void between them (phase 0), as :class:`ParticleStructure`
    bodies (one convex primitive, or the capsules of a grain of arms), with their exact
    volumes (``grain_volumes``: those of the clumps of overlapping arms) and the shape of each
    (``grain_shapes``, an index into ``shape_names``), and the measures of the packing: its
    fraction, contacts, coordination, fabric and order (see :mod:`morphogen.models.granular`)."""

    kind = "granular_assembly"

    def __init__(
        self,
        domain: Domain,
        bodies: Bodies,
        grain_volumes=None,
        grain_shapes=None,
        shape_names=(),
        **kwargs,
    ) -> None:
        kwargs.setdefault("matrix_phase", 0)
        super().__init__(domain, bodies, **kwargs)
        n = len(bodies)
        self.grain_volumes = (
            bodies.volumes() if grain_volumes is None else np.asarray(grain_volumes, float)
        ).reshape(n)
        self.grain_shapes = (
            np.zeros(n, dtype=np.int64)
            if grain_shapes is None
            else np.asarray(grain_shapes, dtype=np.int64).reshape(n)
        )
        self.shape_names = [str(s) for s in shape_names]

    def volume_fraction(self) -> float:
        """The volume of the grains over that of the box (exact volumes; in a box that is not
        periodic, those of the grains cut by it counted whole)."""
        return float(self.grain_volumes.sum() / self.domain.volume)

    def equivalent_diameters(self) -> np.ndarray:
        return np.cbrt(6.0 * self.grain_volumes / math.pi)

    def coordination(self, contact_gap: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
        """The contacts (rows ``(i, j, distance, n)``, the grains closer than ``contact_gap``
        times their mean equivalent diameter) and the number of contacts of each grain."""
        d = self.equivalent_diameters()
        tol = float(contact_gap) * float(d.mean()) if len(d) else 0.0
        rows = self.contacts(tol)
        z = np.bincount(rows[:, :2].astype(np.int64).ravel(), minlength=self.n_bodies)
        return rows, z

    def fabric(self, contact_gap: float = 0.02) -> np.ndarray:
        """The fabric tensor ``<n ⊗ n>`` of the unit vectors between the centres of the
        grains in contact."""
        rows, _ = self.coordination(contact_gap)
        if not len(rows):
            return np.eye(3) / 3.0
        n = rows[:, 3:6]
        return n.T @ n / len(n)

    def order(self) -> float:
        """The nematic order of the third axes of the grains: the largest eigenvalue of
        ``<(3 u ⊗ u - I) / 2>``."""
        if not self.n_bodies:
            return 0.0
        u = self.bodies.rotations[:, :, 2]
        q = 1.5 * (u.T @ u) / len(u) - 0.5 * np.eye(3)
        return float(np.linalg.eigvalsh(q).max())

    def describe(self, contact_gap: float = 0.02) -> dict:
        """The number of grains, their fraction, the mean coordination, the share of the grains
        without contact, the eigenvalues of the fabric (decreasing) and its component along z,
        and the order of the axes."""
        rows, z = self.coordination(contact_gap)
        n = self.n_bodies
        f = self.fabric(contact_gap) if len(rows) else np.eye(3) / 3.0
        ev = np.sort(np.linalg.eigvalsh(f))[::-1]
        out = {
            "n_grains": n,
            "volume_fraction": self.volume_fraction(),
            "mean_coordination": float(2.0 * len(rows) / n) if n else 0.0,
            "isolated_fraction": float(np.mean(z == 0)) if n else 0.0,
            "fabric_1": float(ev[0]),
            "fabric_2": float(ev[1]),
            "fabric_3": float(ev[2]),
            "fabric_zz": float(f[2, 2]),
            "order": self.order(),
        }
        return out

    def _geometry(self) -> dict:
        geo = super()._geometry()
        geo["grain_volumes"] = self.grain_volumes.tolist()
        geo["grain_shapes"] = self.grain_shapes.tolist()
        geo["shape_names"] = list(self.shape_names)
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(
            domain,
            Bodies.from_dict(geometry["bodies"]),
            geometry.get("grain_volumes"),
            geometry.get("grain_shapes"),
            geometry.get("shape_names", ()),
            matrix_phase=geometry.get("matrix_phase", 0),
            matrix_orientation=geometry.get("matrix_orientation"),
            crystals=geometry.get("crystals"),
            **kwargs,
        )


# -- the model ----------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class Granular(Model):
    """Discrete assemblies (see :mod:`morphogen.models.granular`): grains of a shape or of a
    mixture of shapes — convex (spheres, ellipsoids, cuboids, cylinders, the Platonic solids
    and other polyhedra) or of arms (jacks, tetrapods) — of a law of equivalent diameters,
    packed at random, densely (hard-particle Monte Carlo) or on a lattice, turned at random
    or aligned; their contacts, coordination, fabric and order."""

    name = "granular"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "grains"}
    count_label = "grains"

    shape: str = param(
        "sphere",
        doc="The shape of the grains: " + ", ".join(GRAIN_SHAPES) + " (jack: three orthogonal "
        "arms through the centre; tetrapod: four arms along the directions of a tetrahedron)",
        kind="str",
    )
    diameter: Distribution = param(
        Constant(1.0),
        doc="The equivalent diameter of the grains (that of the sphere of the same volume): a "
        "number or a law",
        kind="distribution",
        unit="length",
    )
    aspect_ratio: float | None = param(
        None,
        doc="The extent along the third axis over the extent across (spheroids, cuboids, plates, "
        "rods, needles, lenses)",
    )
    axes: tuple[float, ...] | None = param(
        None, doc="The relative semi-axes of ellipsoids, cuboids and polyhedra", kind="floats"
    )
    exponent: float | None = param(
        None, doc="Cuboids: the exponent p >= 2 of a rounded cuboid (default: sharp edges)"
    )
    arm_ratio: float = param(
        0.2,
        doc="jack, tetrapod: the diameter of the arms over the span of the grain",
        kind="fraction",
    )
    mixture: tuple = param(
        (),
        doc="A mixture of shapes instead: mappings of shape, share (in number) or volume_share "
        "(in volume), diameter (a number or a law, default: that of the model) and their "
        "proportions (aspect_ratio, axes, exponent, arm_ratio)",
        kind="json",
    )
    packing: str = param(
        "dense",
        doc="random (random sequential addition), dense (hard-particle Monte Carlo up to the "
        "fraction or jamming) or lattice (on the sites of a lattice)",
        kind="str",
    )
    orientation: str = param(
        "random",
        doc="random, or aligned (the axes of the grains those of the box, kept by the packing)",
        kind="str",
    )
    lattice: str = param("fcc", doc="lattice: cubic, bcc, fcc or hexagonal", kind="str")
    disorder: float = param(
        0.0,
        doc="lattice: the displacements of the sites along each axis, uniform within half "
        "this part of the side of the cells either way",
        kind="fraction",
    )
    volume_fraction: float | None = param(
        None,
        doc="The volume fraction of the grains (default: random 0.3, dense 0.55, lattice 0.5)",
        kind="fraction",
    )
    number: int | None = param(None, doc="The number of grains instead", kind="int")
    sweeps: int = param(10_000, doc="dense: the largest number of Monte Carlo sweeps", kind="int")
    contact_gap: float = param(
        0.02,
        doc="The grains closer than this part of their mean equivalent diameter are in contact",
        kind="fraction",
    )

    def _validate(self) -> None:
        if self.packing not in PACKINGS:
            raise ValueError(f"packing: one of {', '.join(PACKINGS)}, got {self.packing!r}")
        shapes = grain_shapes(self)
        for g, share in shapes:
            if g.name not in GRAIN_SHAPES:
                raise ValueError(f"shape: one of {', '.join(GRAIN_SHAPES)}, got {g.name!r}")
            if not 0.0 < g.arm_ratio <= 0.5:
                raise ValueError(f"arm_ratio: in (0, 0.5], got {g.arm_ratio!r}")
            if not share >= 0:
                raise ValueError("mixture: shares of zero or more")
            g.spec()
        if not sum(s for _, s in shapes) > 0:
            raise ValueError("mixture: shares not all zero")
        if self.volume_fraction is not None and self.number is not None:
            raise ValueError("give volume_fraction or number, not both")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        if self.number is not None and self.number < 1:
            raise ValueError("number: 1 or more")
        if self.orientation not in ORIENTATIONS:
            raise ValueError(
                f"orientation: one of {', '.join(ORIENTATIONS)}, got {self.orientation!r}"
            )
        if self.lattice not in LATTICES:
            raise ValueError(f"lattice: one of {', '.join(LATTICES)}, got {self.lattice!r}")
        if self.sweeps < 1:
            raise ValueError("sweeps: 1 or more")
        check_positive(self.contact_gap, "contact_gap", allow_zero=True)

    # -- counts -----------------------------------------------------------------------

    def fraction(self) -> float:
        """The volume fraction aimed at."""
        if self.volume_fraction is not None:
            return float(self.volume_fraction)
        return DEFAULT_FRACTION[self.packing]

    def _moment(self, k: int) -> float:
        """The moment of the equivalent diameters of all the grains."""
        if not self._by_kind():
            return self.diameter.moment(k)
        shares = np.array([s for _, s in grain_shapes(self)], dtype=float)
        each = np.array([law.moment(k) for law in _grain_diameters(self)])
        return float(shares @ each / shares.sum())

    def _by_kind(self) -> bool:
        """Whether the shapes of the mixture have sizes of their own or shares in volume."""
        return any(
            dict(cfg).get(key) is not None
            for cfg in self.mixture
            for key in ("diameter", "volume_share")
        )

    def mean_volume(self) -> float:
        return math.pi * self._moment(3) / 6.0

    def expected_count(self, domain: Domain) -> float:
        if self.number is not None:
            return float(self.number)
        return self.fraction() * domain.volume / self.mean_volume()

    def _diameters(self, rng, volume: float) -> np.ndarray:
        if self.number is not None:
            return self.diameter.sample(rng, self.number)
        return _sampled(rng, self.diameter, self.fraction() * volume)

    def _grains_by_kind(self, rng, volume: float) -> tuple[np.ndarray, np.ndarray]:
        """The diameters of the grains of a mixture whose shapes have sizes of their own or
        shares in volume, the largest first, and the index of the shape of each: each shape
        takes its share of the volume (within a grain; at least one grain), or, for a given
        ``number``, each grain its shape at random."""
        laws = _grain_diameters(self)
        shares = np.array([s for _, s in grain_shapes(self)], dtype=float)
        if self.number is not None:
            drawn = rng.choice(len(laws), size=self.number, p=shares / shares.sum())
            parts = [law.sample(rng, int(np.sum(drawn == k))) for k, law in enumerate(laws)]
        else:
            part = shares * np.array([law.moment(3) for law in laws])
            target = self.fraction() * volume * part / part.sum()
            parts = [
                _sampled(rng, law, v) if v > 0 else np.empty(0)
                for law, v in zip(laws, target, strict=True)
            ]
        diameters = np.concatenate(parts)
        kind = np.repeat(np.arange(len(parts)), [len(d) for d in parts])
        order = np.argsort(-diameters, kind="stable")
        return diameters[order], kind[order]

    # -- realizations -----------------------------------------------------------------

    def _grains(self, rng, diameters, kind=None):
        """The bodies of the grains (of the shapes ``kind``, by default drawn at random), their
        exact volumes and the index of the shape of each."""
        shapes = grain_shapes(self)
        names = sorted({g.polyhedron for g, _ in shapes if g.polyhedron is not None})
        table = (
            PolyhedronTable.build([POLYHEDRA[k] for k in names], names)
            if names
            else PolyhedronTable()
        )
        if kind is None:
            shares = np.array([s for _, s in shapes], dtype=float)
            kind = rng.choice(len(shapes), size=len(diameters), p=shares / shares.sum())
        parts, volumes, index = [], [], []
        for k, (g, _) in enumerate(shapes):
            m = np.flatnonzero(kind == k)
            if not len(m):
                continue
            rot = (
                random_rotations(rng, len(m))
                if self.orientation == "random"
                else np.broadcast_to(np.eye(3), (len(m), 3, 3)).copy()
            )
            parts.append(g.bodies(diameters[m], rot, table, names))
            volumes.append(math.pi * diameters[m] ** 3 / 6.0)
            index.append(np.full(len(m), k))
        bodies = Bodies.concatenate(parts) if parts else Bodies.empty(table)
        bodies.table = table
        vol = np.concatenate(volumes) if volumes else np.zeros(0)
        idx = np.concatenate(index) if index else np.zeros(0, dtype=np.int64)
        return bodies, vol, idx, [g.name for g, _ in shapes]

    def _lattice(self, rng, box: np.ndarray):
        """The sites of the lattice of the box at the density of the grains, the sides of its
        cells, the diameters of the grains on them (scaled to the fraction) and the indices of
        their shapes (None: to draw)."""
        volume = float(np.prod(box))
        if self.number is not None:
            density = self.number / volume
            fraction = density * self.mean_volume()
        else:
            fraction = self.fraction()
            density = fraction / self.mean_volume()
        spacing = (LATTICES[self.lattice] / density) ** (1.0 / 3.0)
        if self.lattice == "hexagonal":
            spacing = (2.0 / (math.sqrt(3.0) * density)) ** (1.0 / 3.0)
        sites, cell = lattice_sites(box, spacing, self.lattice)
        kind = None
        if self._by_kind():
            shares = np.array([s for _, s in grain_shapes(self)], dtype=float)
            kind = rng.choice(len(shares), size=len(sites), p=shares / shares.sum())
            d = np.empty(len(sites))
            for k, law in enumerate(_grain_diameters(self)):
                d[kind == k] = law.sample(rng, int(np.sum(kind == k)))
        else:
            d = self.diameter.sample(rng, len(sites))
        d = d * np.cbrt(fraction * volume / (math.pi * np.sum(d**3) / 6.0))
        return sites, cell, d, kind

    def generate(self, domain: Domain, seed: SeedLike = None) -> GranularAssembly:
        rng, seed_info = make_rng(seed)
        box = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        if self.packing == "lattice":
            sites, cell, diameters, kind = self._lattice(rng, box)
        elif self._by_kind():
            diameters, kind = self._grains_by_kind(rng, float(np.prod(box)))
        else:
            diameters, kind = np.sort(self._diameters(rng, float(np.prod(box))))[::-1], None
        bodies, volumes, kind, names = self._grains(rng, diameters, kind)
        n = len(bodies)
        summary: dict = {"packing": self.packing}
        scale = np.ones(n)
        if n == 0:
            pos, rot = np.zeros((0, 3)), np.zeros((0, 3, 3))
        elif self.packing == "random":
            pos = random_addition(
                bodies, box, periodic=True, gap=0.0, rng=rng, max_attempts=20_000 * n
            )
            rot = bodies.rotations
        elif self.packing == "dense":
            turn = 0.2 if self.orientation == "random" else 0.0
            pos, rot, scale, done = pack(bodies, box, rng=rng, sweeps=self.sweeps, turn=turn)
            summary["sweeps"] = done
            summary["smallest_scale"] = float(scale.min())
        else:
            site_of = rng.permutation(len(sites))
            jitter = float(self.disorder) * cell

            def near_sites(rng, i, k):
                return sites[site_of[i]] + jitter * (rng.random((k, 3)) - 0.5)

            try:
                pos = random_addition(
                    bodies,
                    box,
                    periodic=True,
                    gap=0.0,
                    rng=rng,
                    max_attempts=2000 * n,
                    order=np.arange(n),
                    candidates=near_sites,
                    per_body=1000,
                )
            except RuntimeError:
                raise ValueError(
                    f"the grains do not fit on the {self.lattice} lattice at this fraction: "
                    "lower it, align the grains or give them a disorder"
                ) from None
            rot = bodies.rotations
        if n:
            bodies = _scaled(bodies, scale)
            volumes = volumes * scale**3
        bodies.centers = lower + np.mod(pos, box)
        bodies.rotations = np.asarray(rot, dtype=float).reshape(n, 3, 3)
        packed = GranularAssembly(
            Domain(size=tuple(box), origin=tuple(lower), periodic=True),
            bodies,
            volumes,
            kind,
            names,
        )
        summary.update(packed.describe(self.contact_gap))
        if not domain.periodic:  # the window: the grains and their images that meet it
            bodies, volumes, kind = _images_in(packed, domain)
        out = GranularAssembly(domain, bodies, volumes, kind, names, model=self, seed=seed_info)
        out.metadata["summary"] = summary
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        shapes = grain_shapes(self)
        out: dict[str, float] = {
            "mean_volume": self.mean_volume(),
            "mean_diameter": self._moment(1),
            "volume_fraction": self.fraction() if self.number is None else math.nan,
        }
        if self.number is None:
            out["number_density"] = self.fraction() / self.mean_volume()
        elif domain is not None:
            out["number_density"] = self.number / domain.volume
            out["volume_fraction"] = self.number * self.mean_volume() / domain.volume
        spherical = all(g.name == "sphere" for g, _ in shapes)
        out["isostatic_coordination"] = 6.0 if spherical else 12.0
        if len(shapes) == 1:
            g = shapes[0][0]
            plain = g.axes is None and g.aspect_ratio is None and g.exponent is None
            if plain and g.name in MRJ:
                out["mrj_fraction"] = MRJ[g.name]
            if plain and g.name in DENSEST:
                out["densest_fraction"] = DENSEST[g.name]
        return out


def _sampled(rng, law: Distribution, target: float) -> np.ndarray:
    """Diameters drawn from a law up to the volume ``target`` of their spheres, within half the
    last one; one at least."""
    mean_v = math.pi * law.moment(3) / 6.0
    d = np.empty(0)
    while True:
        d = np.concatenate([d, law.sample(rng, int(1.1 * target / mean_v) + 16)])
        cum = np.cumsum(math.pi * d**3 / 6.0)
        if cum[-1] >= target:
            break
    k = int(np.searchsorted(cum, target))
    n = k + 1 if k == 0 or cum[k] - target <= target - cum[k - 1] else k
    return d[:n]


def _scaled(bodies: Bodies, scale) -> Bodies:
    """The bodies scaled about their centres (their primitives, sizes and offsets)."""
    owner = np.repeat(np.arange(len(bodies)), bodies.count)
    s = np.asarray(scale, dtype=float)[owner]
    params = bodies.params.copy()
    params[:, :3] *= s[:, None]
    return Bodies(
        bodies.centers,
        bodies.rotations,
        bodies.phases,
        bodies.start,
        bodies.count,
        bodies.codes,
        params,
        bodies.offsets * s[:, None],
        bodies.axes_in_body,
        bodies.poly,
        bodies.table,
    )


def _images_in(packed: GranularAssembly, window: Domain):
    """The grains of a periodic packing and their periodic images that meet a window of its
    box (a box that is not periodic)."""
    b = packed.bodies
    lengths = np.asarray(packed.domain.lengths, dtype=float)
    radii = b.body_radii()
    parts, vols, kinds = [], [], []
    for shift in np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), axis=-1).reshape(-1, 3):
        moved = b.centers + shift * lengths
        keep = window.distance_to_box(moved) <= radii
        if keep.any():
            parts.append(b.subset(keep).translated(shift * lengths))
            vols.append(packed.grain_volumes[keep])
            kinds.append(packed.grain_shapes[keep])
    if not parts:
        return Bodies.empty(b.table), np.zeros(0), np.zeros(0, dtype=np.int64)
    out = Bodies.concatenate(parts)
    out.table = b.table
    return out, np.concatenate(vols), np.concatenate(kinds)
