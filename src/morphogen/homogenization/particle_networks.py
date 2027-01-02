"""The conductivity of a material filled with conducting particles that do not touch: the
network of their junctions, each a contact or a gap that the electrons tunnel through.

In a polymer filled with graphene platelets, nanotubes or carbon black, the particles conduct
far better than the junctions between them, and the matrix hardly at all. Each particle is then
at one potential, and two particles whose surfaces are ``δ`` apart are joined by the conductance

    G = G₀ exp(-2 δ / ξ)

(``G₀`` that of a contact; ``ξ`` the tunnelling length, 0.1 to 10 nm: :func:`tunnelling_length`).
No gap is too wide by decree: the conductivity falls as the particles move apart, without a
threshold of its own (Ambrosetti, Grimaldi, Balberg, Maeder, Danani & Ryser 2010), until it
meets that of the matrix, in parallel with it.

* :class:`ParticleNetwork`: the network of a realization, from the exact distances between the
  surfaces of its bodies (spheres, spheroids, platelets, rods, polyhedra, clumps, curved
  fibres...), with all the images of a periodic box.
* :meth:`ParticleNetwork.critical_gaps`: the critical gap ``δ_c`` along each axis, the least
  for which the junctions no wider than it cross the material (a path that closes around the
  periodic box). The critical path estimate of the conductivity is ``σ ≈ σ₀ exp(-2 δ_c / ξ)``,
  ``σ₀`` of the order of ``0.1 G₀ / D``: geometry alone, for any ``ξ``.
* :meth:`ParticleNetwork.conductivity`: the conductivity tensor by the laws of Kirchhoff, on
  the periodic network, ``E · σ E = min_u (1 / V) Σ G (E · d + u_j - u_i)²``: by
  conjugate gradients or a sparse factorization while the strongest junctions are within six
  decades of the critical one, else by the star-mesh transformation
  (:mod:`morphogen.kernels.star_mesh`), which keeps its precision over any number of decades,
  where a matrix of the potentials is singular in double precision.
* :meth:`ParticleNetwork.shares`: the part of the power lost in the junctions between each two
  kinds of particles: which ones hold the conductivity back.
* :func:`network_study`: the critical gaps and conductivities of independent realizations, with
  their standard errors (the mean of the logarithm: conductivities of networks spread over
  decades).
* :func:`critical_gap_formula`: the closed forms of Ambrosetti et al. for spheres, prolate
  spheroids, spherocylinders and oblate spheroids.

In a box that is not periodic, the faces normal to each axis in turn are electrodes, from which
the electrons tunnel to the particles near them as between particles.

What the network leaves out: the resistance of the particles themselves (long nanotubes), the
conduction of the matrix (to be added: it is in parallel), the charging of very small particles
and the dependence on the temperature.

Units: lengths in the unit of the structure, ``G₀`` in siemens: conductivities in siemens per
that unit. Theory notes §491."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from scipy.sparse import csgraph

from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.kernels.star_mesh import reduce_network, wrapping_edges
from morphogen.models.base import Microstructure, Model
from morphogen.models.fillets import FilletedUnion
from morphogen.models.particles import Bodies, ParticleStructure, axes_from_directions
from morphogen.models.union import PrimitiveUnion
from morphogen.seeding import derive_seed
from morphogen.stopping import checkpoint

__all__ = [
    "CRITICAL_SHAPES",
    "NetworkConductivity",
    "NetworkStudy",
    "ParticleGaps",
    "ParticleNetwork",
    "critical_gap_formula",
    "network_study",
    "particle_gaps",
    "tunnelling_length",
]

#: The pairs of bodies examined at once (their exact distances, in memory)
_PAIRS = 4_000_000
#: The largest conductance over that of the critical junction (a junction as good as perfect)
_PERFECT = 1e100
#: The logarithm of the ratio of the critical junctions of two axes beyond which each has a
#: reduction of its own
_APART = 200.0
#: The share of the nodes that the least joined one meets from which a full matrix is faster
_FULL = 0.35
#: The logarithms of the largest conductance over that of the critical junction, up to which a
#: matrix of the potentials keeps ten digits or so, and of the largest over the smallest up to
#: which conjugate gradients converge in some hundreds of iterations; the number of particles
#: below which the star-mesh transformation is as fast
_STRONGEST = 13.8
_SPREAD = 18.5
_SMALL = 200
#: The planes of the components of the reduced form, 11, 22, 33, 23, 31, 12
_PLANES = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
_AXES = "xyz"


def tunnelling_length(barrier: float, mass: float = 1.0) -> float:
    """The tunnelling length ``ξ = ħ / √(2 m ΔE)`` in metres, for a barrier of height ``ΔE`` in
    electronvolts and electrons of an effective ``mass`` in units of that of the electron (the
    square barrier of Simmons 1963 at a small voltage): 0.2 nm for 1 eV, 0.6 nm for 0.1 eV."""
    if not (barrier > 0 and mass > 0):
        raise ValueError("tunnelling_length: a positive barrier (eV) and effective mass")
    hbar, electron, charge = 1.054571817e-34, 9.1093837139e-31, 1.602176634e-19
    return hbar / math.sqrt(2.0 * mass * electron * barrier * charge)


#: The shapes of :func:`critical_gap_formula`
CRITICAL_SHAPES = ("sphere", "spheroid", "spherocylinder")


def critical_gap_formula(shape: str, fraction: float, aspect_ratio: float = 1.0) -> float:
    """The critical gap over the largest dimension ``D`` of hard particles of one size,
    dispersed and turned at random, at the volume ``fraction``: the fits of Ambrosetti et al.
    (2010) to their simulations, ``δ_c / D``. ``aspect_ratio``: the extent along the third axis
    over that across, as in the models of particles.

    * ``sphere``: ``1.65 (1 - φ)³ / (12 φ (2 - φ))``, for ``φ`` of 0.1 or more;
    * ``spheroid`` or ``spherocylinder`` of an aspect ratio ``r`` of 5 or more: ``γ / (r² φ (1 +
      8 φ))``, ``γ`` = 0.4 and 0.6, while the particles coated by half the gap stay as long (``r``
      of the coated ones of 5 or more);
    * ``spheroid`` of an aspect ratio of 0.1 or less: the root ``x`` of ``18.48 x^(3/4) + 6π x² +
      8 x³ = 2.8 r / φ`` (fitted below 1/100; within some 10 % at 1/10)."""
    if shape not in CRITICAL_SHAPES:
        raise ValueError(f"shape: one of {', '.join(CRITICAL_SHAPES)}, got {shape!r}")
    phi, r = float(fraction), float(aspect_ratio)
    if not 0 < phi < 1:
        raise ValueError("fraction: a volume fraction, between 0 and 1")
    if not r > 0:
        raise ValueError("aspect_ratio: positive")
    if shape == "sphere":
        if phi < 0.1:
            raise ValueError("critical_gap_formula: spheres of a fraction of 0.1 or more")
        return 1.65 * (1.0 - phi) ** 3 / (12.0 * phi * (2.0 - phi))
    if r >= 5:
        gap = (0.4 if shape == "spheroid" else 0.6) / (r * r * phi * (1.0 + 8.0 * phi))
        if (1.0 + gap) / (1.0 / r + gap) < 5:  # (the particles coated by half the gap)
            raise ValueError(
                "critical_gap_formula: too dilute for its range (long particles coated by half "
                "the gap, no longer five times longer than wide): simulate them"
            )
        return gap
    if shape == "spheroid" and r <= 0.1:
        load = 2.8 * r / phi

        def excess(x):
            return 12.0 * 1.54 * x**0.75 + 6.0 * math.pi * x * x + 8.0 * x**3 - load

        return float(brentq(excess, 0.0, 1.0 + load, xtol=1e-14))
    raise ValueError(
        "critical_gap_formula: spheres, aspect ratios of 5 or more, or spheroids of 0.1 or less "
        "(between them, simulate the particles)"
    )


# -- the gaps -------------------------------------------------------------------------------


@dataclass
class ParticleGaps:
    """The gaps between the surfaces of the particles up to ``reach``: ``pairs`` ``(i, j)``, the
    ``images`` of ``j`` (its shift in sides of the periodic box) and the ``gaps`` (0 for two
    particles that overlap)."""

    pairs: np.ndarray
    images: np.ndarray
    gaps: np.ndarray
    reach: float

    def __len__(self) -> int:
        return len(self.gaps)

    def below(self, gap: float) -> ParticleGaps:
        """Those no wider than ``gap``."""
        keep = self.gaps <= gap
        return ParticleGaps(self.pairs[keep], self.images[keep], self.gaps[keep],
                            min(float(gap), self.reach))  # fmt: skip


def _segment_bodies(segments, box, periodic: bool):
    """The straight segments as bodies (spherocylinders, or cylinders with flat caps), and the
    perfect links ``(i, j, image)`` between those that share an end: the chains of a curved
    fibre, the struts of a frame."""
    start, end = segments.start, segments.end
    axis = end - start
    length = np.linalg.norm(axis, axis=1)
    turn = np.where(length[:, None] > 0, axis / np.maximum(length, 1e-300)[:, None], [0, 0, 1.0])
    n = len(segments)
    params = np.column_stack([segments.radii, segments.radii, 0.5 * length, np.zeros(n)])
    code = K.CAPSULE if segments.round_caps else K.CYLINDER
    bodies = Bodies.single(
        0.5 * (start + end), axes_from_directions(turn), np.ones(n), code, params
    )
    if n < 2:
        return bodies, np.zeros((0, 5), dtype=np.int64)
    points = np.concatenate([start, end])
    owner = np.tile(np.arange(n), 2)
    tol = 1e-7 * float(np.max(box))
    wrapped = np.mod(points, box) if periodic else points
    key = np.round(wrapped / tol).astype(np.int64)
    if periodic:
        key = np.mod(key, np.round(box / tol).astype(np.int64))
    order = np.lexsort(key.T)
    same = np.all(key[order[1:]] == key[order[:-1]], axis=1)
    a, b = order[:-1][same], order[1:][same]
    image = np.round((points[a] - points[b]) / box).astype(np.int64) * int(periodic)
    keep = owner[a] != owner[b]
    a, b, image = a[keep], b[keep], image[keep]
    return bodies, np.column_stack([owner[a], owner[b], image])


def _conductors(structure: Microstructure, phases):
    """The conducting bodies of a structure, the perfect links between them, their kinds and
    the names of these kinds."""
    box = np.asarray(structure.domain.lengths, dtype=float)
    lower = np.asarray(structure.domain.lower, dtype=float)
    links = np.zeros((0, 5), dtype=np.int64)
    if isinstance(structure, ParticleStructure):
        bodies = structure.bodies
        if phases is None:
            keep = bodies.phases != structure.matrix_phase
        else:
            keep = np.isin(bodies.phases, np.atleast_1d(np.asarray(phases, dtype=np.int64)))
        names = list(getattr(structure, "shape_names", []))
        if names:
            kinds = np.asarray(structure.grain_shapes, dtype=np.int64)
            names = [n if names.count(n) == 1 else f"{n} {k + 1}" for k, n in enumerate(names)]
        else:
            found = [int(p) for p in np.unique(bodies.phases)]
            kinds = np.searchsorted(found, bodies.phases)
            names = [structure.phase_names.get(p, f"phase {p}") for p in found]
        kinds = kinds[keep]
        bodies = bodies.subset(keep)
    elif isinstance(structure, PrimitiveUnion) and not isinstance(structure, FilletedUnion):
        if phases is not None and 1 not in np.atleast_1d(phases):
            raise ValueError("phases: the spheres and segments of this structure are its phase 1")
        spheres, segments = structure.spheres, structure.segments
        n = len(spheres)
        parts, kinds, names = [], [], []
        if n:
            size = np.column_stack([np.tile(spheres.radii[:, None], (1, 3)), np.zeros(n)])
            frames = np.broadcast_to(np.eye(3), (n, 3, 3))
            parts.append(Bodies.single(spheres.centers, frames, np.ones(n), K.SPHERE, size))
            kinds.append(np.zeros(n, dtype=np.int64))
            names.append("spheres")
        if len(segments):
            body, links = _segment_bodies(segments, box, bool(structure.domain.periodic))
            links = links + np.array([n, n, 0, 0, 0])
            parts.append(body)
            kinds.append(np.full(len(segments), len(names), dtype=np.int64))
            names.append("fibres")
        bodies = Bodies.concatenate(parts)
        kinds = np.concatenate(kinds) if kinds else np.zeros(0, dtype=np.int64)
    else:
        raise TypeError(
            f"a network of particles takes bodies of exact shapes (the models of spheres, "
            f"particles, grains and fibres), not {structure.kind!r}; on its voxels, the "
            "conductivity of the phases by the solvers of the apparent properties"
        )
    return bodies.translated(-lower), links, kinds, names


class ParticleNetwork:
    """The network of the junctions between the conducting particles of a realization (see
    :mod:`morphogen.homogenization.particle_networks`).

    ``structure``: a realization of bodies of exact shapes (:class:`ParticleStructure
    <morphogen.models.particles.ParticleStructure>` or spheres and segments), or several in
    the same box (nanotubes of one model and carbon black of another), whose bodies may then
    overlap: a contact. ``phases``: the phases that conduct (by default all but the matrix).
    The ``kinds`` of the particles are the shapes of a mixture, the phases, or the structures
    when there are several, with their ``kind_names``. The segments that share an end (curved
    fibres, frames) are one conductor."""

    def __init__(self, structure, *, phases=None) -> None:
        many = isinstance(structure, Sequence)
        items = list(structure) if many else [structure]
        if not items:
            raise ValueError("a network of particles: at least one structure")
        first = items[0].domain
        for other in items[1:]:
            d = other.domain
            if not (np.allclose(d.lengths, first.lengths) and np.allclose(d.lower, first.lower)
                    and bool(d.periodic) == bool(first.periodic)):  # fmt: skip
                raise ValueError("a network of several structures: all in the same box")
        parts, links, kinds, names, shift = [], [], [], [], 0
        for k, item in enumerate(items):
            body, link, kind, name = _conductors(item, phases)
            if many and len(items) > 1:  # a kind for each structure
                kind = np.full(len(body), k, dtype=np.int64)
                model = getattr(item, "model", None)
                name = [f"{k + 1}: {model.name if model is not None else item.kind}"]
            parts.append(body)
            links.append(link + np.array([shift, shift, 0, 0, 0]))
            kinds.append(kind)
            names += name
            shift += len(body)
        self.domain = first
        self.bodies = parts[0] if len(parts) == 1 else _joined(parts)
        self.kinds = np.concatenate(kinds)
        self.kind_names = names
        self._links = np.concatenate(links)
        self._box = np.asarray(first.lengths, dtype=float)
        self._periodic = bool(first.periodic)
        pos = self.bodies.centers
        if self._periodic:  # the images of the links follow the centres brought into the box
            turns = np.floor(pos / self._box)
            inside = pos - turns * self._box
            turns[inside >= self._box] += 1
            self._pos = np.ascontiguousarray(np.clip(pos - turns * self._box, 0.0, None))
            turns = turns.astype(np.int64)
            i, j = self._links[:, 0], self._links[:, 1]
            self._links = self._links.copy()
            self._links[:, 2:] += turns[j] - turns[i]
        else:
            self._pos = np.ascontiguousarray(pos)
        self._radii = self.bodies.body_radii()
        self._gaps: ParticleGaps | None = None
        self._walls: np.ndarray | None = None

    # -- geometry ------------------------------------------------------------------------

    def __len__(self) -> int:
        """The number of bodies: of straight segments for curved fibres."""
        return len(self.bodies)

    @property
    def conductors(self) -> int:
        """The number of particles: the segments joined end to end count as one."""
        n = len(self)
        if not len(self._links):
            return n
        i, j = self._links[:, 0], self._links[:, 1]
        joints = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        return int(csgraph.connected_components(joints, directed=False)[0])

    @property
    def volume_fraction(self) -> float:
        """The volume of the particles over that of the box (the volumes where they overlap
        counted as often; a ball counted once at the joints of the segments of a fibre)."""
        total = float(self.bodies.volumes().sum())
        if len(self._links):
            r = self.bodies.params[self.bodies.start[self._links[:, 0]], 0]
            total -= float(np.sum(4.0 / 3.0 * math.pi * r**3))
        return total / float(np.prod(self._box))

    def gaps(self, reach: float) -> ParticleGaps:
        """The gaps between the surfaces of the particles up to ``reach``, each pair once with
        each of its images (exact: 1e-9 of them)."""
        reach = float(reach)
        if not reach >= 0:
            raise ValueError("reach: a distance, zero or more")
        if self._gaps is None or self._gaps.reach < reach:
            self._gaps = self._measure(reach)
        return self._gaps if self._gaps.reach == reach else self._gaps.below(reach)

    def _measure(self, reach: float) -> ParticleGaps:
        args = self.bodies.kernel_args()
        table = self.bodies.table.kernel_args()[:3]
        found, values = [], []
        first, n = 0, len(self)
        wide = np.nextafter(reach, np.inf)
        while first < n:
            checkpoint()
            rows, first = K.near_images(self._pos, self._radii, self._box, self._periodic, wide,
                                        first, _PAIRS)  # fmt: skip
            d = K.image_gaps(rows, self._pos, self.bodies.rotations, *args, self._box, wide,
                             *table)  # fmt: skip
            keep = d <= reach
            found.append(rows[keep])
            values.append(d[keep])
        rows = np.concatenate(found) if found else np.zeros((0, 5), dtype=np.int64)
        gaps = np.concatenate(values) if values else np.zeros(0)
        return ParticleGaps(rows[:, :2], rows[:, 2:], gaps, reach)

    def _wall_gaps(self) -> np.ndarray:
        """The gaps of each particle to the lower and upper faces along each axis."""
        if self._walls is None:
            b = self.bodies
            args = b.kernel_args()[:7]
            far = K.body_extents(b.rotations, *args, *b.table.kernel_args()[:3])
            low = self._pos - far[:, :, 0]
            high = self._box - self._pos - far[:, :, 1]
            self._walls = np.maximum(np.stack([low, high], axis=2), 0.0)
        return self._walls

    # -- the edges -----------------------------------------------------------------------

    def _start(self) -> float:
        """A first reach: a fraction of the spacing of the particles."""
        n = max(len(self), 1)
        return 0.25 * (float(np.prod(self._box)) / n) ** (1.0 / 3.0)

    def _edges(self, found: ParticleGaps, axis: int | None):
        """The edges ``tail, head, winding, gap, kinds`` of the network (a perfect link: a gap
        of -inf); with an ``axis``, in a box that is not periodic, the electrodes on its faces
        as the node ``n``, one side of the box apart, of a kind of their own after the
        others."""
        links = self._links
        tail = np.concatenate([links[:, 0], found.pairs[:, 0]])
        head = np.concatenate([links[:, 1], found.pairs[:, 1]])
        w = np.concatenate([links[:, 2:], found.images])
        gap = np.concatenate([np.full(len(links), -np.inf), found.gaps])
        a, b = self.kinds[tail], self.kinds[head]
        if axis is not None:
            walls = self._wall_gaps()[:, axis]
            n = len(self)
            for side in range(2):
                near = np.flatnonzero(walls[:, side] <= found.reach)
                turn = np.zeros((len(near), 3), dtype=np.int64)
                turn[:, axis] = side
                node = np.full(len(near), n)
                tail = np.concatenate([tail, node if side == 0 else near])
                head = np.concatenate([head, near if side == 0 else node])
                w = np.concatenate([w, turn])
                gap = np.concatenate([gap, walls[near, side]])
                a = np.concatenate([a, self.kinds[near]])
                b = np.concatenate([b, np.full(len(near), len(self.kind_names))])
        return tail, head, w, gap, a, b

    def _critical(self, cost, tail, head, w) -> np.ndarray:
        """The least cost along each axis that lets the edges no dearer wrap around the box."""
        order = np.argsort(cost, kind="stable")
        k = wrapping_edges(len(self) + 1, tail[order], head[order], w[order])
        return np.array([cost[order[e]] if e >= 0 else np.inf for e in k])

    def _solved(self, cost_of, slope: float, margin: float):
        """The edges whose cost is within ``margin`` of the critical one along every axis, by
        runs of edges (one for a periodic box, one per axis otherwise): ``(edges, cost,
        critical)``. ``slope``: a cost is at least ``slope`` times the gap."""
        reach = self._start() if self._gaps is None else self._gaps.reach
        limit = 1.001 * float(self._box.max())  # (there, a particle meets its own image)
        while True:
            found = self.gaps(reach)
            runs, worst = [], 0.0
            for axis in (None,) if self._periodic else (0, 1, 2):
                edges = self._edges(found, axis)
                cost = cost_of(*edges[3:])
                critical = self._critical(cost, *edges[:3])
                if axis is not None:
                    critical = np.where(np.arange(3) == axis, critical, -np.inf)
                worst = max(worst, float(critical.max()))
                runs.append((edges, cost, critical))
            need = (worst + margin) / slope if np.isfinite(worst) else 2.0 * reach
            if need <= reach or (not np.isfinite(worst) and reach >= limit):
                return runs
            reach = need if np.isfinite(worst) else min(need, limit)

    def critical_gaps(self) -> np.ndarray:
        """The critical gap along each axis: the widest junction that the easiest way across the
        material has to go through (``x, y, z``), zero when contacts suffice."""
        if not len(self):
            return np.full(3, np.inf)
        runs = self._solved(lambda gap, a, b: gap, 1.0, 0.0)
        best = np.max([critical for _, _, critical in runs], axis=0)
        return np.maximum(best, 0.0)

    # -- the conductivity ------------------------------------------------------------------

    def _costs(self, length: float, conductance):
        """The function that gives ``-ln(G / G_max)`` of the edges, and ``G_max``."""
        k = max(len(self.kind_names), 1)
        value = np.asarray(conductance, dtype=float)
        if value.ndim == 0:
            table = np.full((k, k), float(value))
        elif value.shape == (k, k) and np.allclose(value, value.T):
            table = value
        else:
            raise ValueError(f"conductance: that of a contact, or a symmetric table of the {k} "
                             f"kinds of particles ({', '.join(self.kind_names)})")  # fmt: skip
        if not (np.all(table >= 0) and table.max() > 0):
            raise ValueError("conductance: positive")
        loss = np.zeros((k + 1, k + 1))
        with np.errstate(divide="ignore"):
            loss[:k, :k] = -np.log(table / table.max())
        loss[:k, k] = loss[k, :k] = np.diag(loss)[:k]  # with an electrode, as with its own kind

        def cost(gap, a, b):
            return np.where(
                np.isneginf(gap), -np.inf, 2.0 * np.maximum(gap, 0.0) / length + loss[a, b]
            )

        return cost, float(table.max())

    def _reduced(self, runs, margin: float, change=None, base=None):
        """The reduced form of the network over the conductance of a junction of the cost
        ``base``, and this cost: by default, the critical one of the easiest axis. ``change``:
        added to the costs."""
        if base is None:
            base = min(float(c[np.isfinite(c)].min(initial=np.inf)) for _, _, c in runs)
        form = np.zeros((3, 3))
        if not np.isfinite(base):
            return form, base
        for (tail, head, w, _, a, b), cost, critical in runs:
            axis = np.flatnonzero(np.isfinite(critical))
            if not len(axis):
                continue
            keep = cost <= critical[axis].max() + margin
            e = cost[keep] - base
            if change is not None:
                e = e + change(a[keep], b[keep])
            g = np.exp(np.minimum(-e, math.log(_PERFECT)))
            strongest = float(critical[axis].max()) - base - float(e.min())
            c = _form(len(self) + 1, tail[keep], head[keep], g, w[keep], strongest)
            for value, (p, q) in zip(c, _PLANES, strict=True):
                if self._periodic or (p == q and p in axis):
                    form[p, q] = form[q, p] = value
                elif p != q:
                    form[p, q] = form[q, p] = np.nan
        return form, base

    def conductivity(self, length: float, *, conductance=1.0,
                     drop: float = 1e-6) -> NetworkConductivity:  # fmt: skip
        """The conductivity of the network at the tunnelling ``length`` ``ξ``. ``conductance``:
        ``G₀``, that of a contact, or a symmetric table of it for the pairs of
        ``kind_names``. ``drop``: the junctions whose conductance is below this part of that of
        the critical one (of the least conducting axis) are left out."""
        length = float(length)
        if not length > 0:
            raise ValueError("length: a tunnelling length, positive")
        if not 0 < drop < 1:
            raise ValueError("drop: between 0 and 1")
        if not len(self):
            nothing = np.zeros((3, 3))
            return NetworkConductivity(nothing, np.full(3, -np.inf), np.full(3, np.inf), length, 0,
                                       0)  # fmt: skip
        cost, top = self._costs(length, conductance)
        margin = -math.log(drop)
        runs = self._solved(cost, 2.0 / length, margin)
        if min(float(c.min()) if self._periodic else float(c.max()) for _, _, c in runs) == -np.inf:
            raise ValueError(
                "the fibres joined end to end cross the box: the conductivity is that of their "
                "own matter, not of the junctions between them"
            )
        form, base = self._reduced(runs, margin)
        scale = np.outer(self._box, self._box) / float(np.prod(self._box)) * top
        with np.errstate(divide="ignore", under="ignore"):
            logs = (np.log(np.diag(form) * np.diag(scale)) - base) / math.log(10.0)
            tensor = form * scale * math.exp(-base) if np.isfinite(base) else form
        for axis in range(3):  # an axis far harder than the easiest one: from its own junction
            own = float(np.max([c[axis] for _, _, c in runs]))
            if np.isfinite(own) and own - base > _APART:
                alone = self._reduced(runs, margin, base=own)[0][axis, axis]
                logs[axis] = (math.log(alone * scale[axis, axis]) - own) / math.log(10.0)
                tensor[axis, axis] = 10.0 ** logs[axis]
        count = int(sum(np.count_nonzero(c <= cr[np.isfinite(cr)].max(initial=-np.inf) + margin)
                        for _, c, cr in runs))  # fmt: skip
        gaps = self.critical_gaps()
        return NetworkConductivity(tensor, logs, gaps, length, self.conductors, count)

    def shares(self, length: float, *, conductance=1.0, drop: float = 1e-6) -> dict:
        """The part of the power that is lost in the junctions between each two kinds of
        particles (``{(kind, kind): part}``, their sum 1), for the mean of the three axes:
        ``∂ ln σ / ∂ ln G₀`` of those junctions, hence where a better contact would serve. In a
        box that is not periodic, the junctions with the ``"electrodes"`` too."""
        cost, _ = self._costs(float(length), conductance)
        margin = -math.log(drop)
        runs = self._solved(cost, 2.0 / float(length), margin)
        out = {}
        step = 1e-3
        names = [*self.kind_names] + ([] if self._periodic else ["electrodes"])
        for a in range(len(self.kind_names)):
            for b in range(a, len(names)):

                def change(p, q, sign, a=a, b=b):
                    same = ((p == a) & (q == b)) | ((p == b) & (q == a))
                    return -sign * step * same

                value = []
                for sign in (1.0, -1.0):
                    form, _ = self._reduced(runs, margin, lambda p, q, s=sign: change(p, q, s))
                    value.append(np.log(np.sum(np.diag(form) * self._box**2)))
                out[names[a], names[b]] = float((value[0] - value[1]) / (2.0 * step))
        return out


def _form(n: int, tail, head, g, w, strongest: float) -> np.ndarray:
    """The reduced form of a network (see :mod:`morphogen.kernels.star_mesh`): its components 11,
    22, 33, 23, 31, 12. ``strongest``: the logarithm of its largest conductance over that of
    the critical junction of its least conducting axis, which the round-off of a matrix of the
    potentials multiplies."""
    if n > _SMALL and strongest <= _STRONGEST:
        drops = _drops(n, tail, head, g, w)
        if drops is not None:
            return np.array([np.sum(g * drops[:, p] * drops[:, q]) for p, q in _PLANES])
    return reduce_network(n, tail, head, g, w, _FULL)[0]


def _drops(n: int, tail, head, g, w) -> np.ndarray | None:
    """The drops of potential of the junctions under a unit drop across the box along each
    axis, by a matrix of the potentials (None where it fails)."""
    rows, columns = np.concatenate([tail, head]), np.concatenate([head, tail])
    links = sp.coo_matrix((np.tile(g, 2), (rows, columns)), shape=(n, n))
    diagonal = np.bincount(rows, np.tile(g, 2), n)
    matrix = (sp.diags(diagonal) - links).tocsc()
    turn = g[:, None] * w
    rhs = np.stack([np.bincount(tail, t, n) - np.bincount(head, t, n) for t in turn.T], axis=1)
    u = np.zeros((n, 3))
    if math.log(g.max() / g.min()) <= _SPREAD:
        scale = sp.diags(1.0 / np.where(diagonal > 0, diagonal, 1.0))
        for axis in np.flatnonzero(w.any(axis=0)):
            u[:, axis], failed = spla.cg(matrix, rhs[:, axis], rtol=1e-10, maxiter=5_000, M=scale)
            if failed:
                return None
    else:  # the first node of each cluster held
        _, label = csgraph.connected_components(links, directed=False)
        held = np.unique(label, return_index=True)[1]
        free = np.ones(n, dtype=bool)
        free[held] = False
        try:
            factors = spla.splu(matrix[free][:, free], permc_spec="MMD_AT_PLUS_A",
                                diag_pivot_thresh=0.0, options={"SymmetricMode": True})  # fmt: skip
        except RuntimeError:
            return None
        u[free] = factors.solve(rhs[free])
    return w + u[head] - u[tail]


def _joined(parts: list[Bodies]) -> Bodies:
    """The bodies of several structures in one set, with the polyhedra of all of them."""
    tables = [b.table for b in parts if (b.poly >= 0).any()]
    if len({id(t) for t in tables}) > 1:
        raise ValueError("a network of several structures: polyhedra in one of them at most")
    out = Bodies.concatenate(parts)
    if tables:
        out.table = tables[0]
    return out


@dataclass
class NetworkConductivity:
    """The conductivity of a network of particles (:meth:`ParticleNetwork.conductivity`): its
    ``tensor`` (the diagonal alone in a box that is not periodic, the electrodes being on two
    faces at a time), the decimal logarithm ``log10`` of its three diagonal components (finite
    where the tensor underflows), the ``critical_gaps`` along the axes, the tunnelling
    ``length`` and the numbers of ``particles`` and of ``junctions`` kept."""

    tensor: np.ndarray
    log10: np.ndarray
    critical_gaps: np.ndarray
    length: float
    particles: int
    junctions: int

    @property
    def mean(self) -> float:
        """A third of the trace of the tensor."""
        return float(np.trace(self.tensor) / 3.0)

    @property
    def prefactors(self) -> np.ndarray:
        """``σ exp(2 δ_c / ξ)`` along each axis: the ``σ₀`` of the critical path estimate."""
        return 10.0 ** (self.log10 + 2.0 * self.critical_gaps / self.length / math.log(10.0))

    def to_dict(self) -> dict:
        out = {f"conductivity_{a}{a}": float(self.tensor[k, k]) for k, a in enumerate(_AXES)}
        for p, q in ((1, 2), (2, 0), (0, 1)):
            if np.isfinite(self.tensor[p, q]):
                out[f"conductivity_{_AXES[p]}{_AXES[q]}"] = float(self.tensor[p, q])
        for k, a in enumerate(_AXES):
            out[f"log10_conductivity_{a}"] = float(self.log10[k])
            out[f"critical_gap_{a}"] = float(self.critical_gaps[k])
        out["tunnelling_length"] = self.length
        out["particles"] = self.particles
        out["junctions"] = self.junctions
        return out


def particle_gaps(structure, reach: float, *, phases=None) -> ParticleGaps:
    """The gaps between the surfaces of the particles of a realization up to ``reach``, with
    every image of a periodic box (:meth:`ParticleNetwork.gaps`)."""
    return ParticleNetwork(structure, phases=phases).gaps(reach)


# -- realizations ------------------------------------------------------------------------------


@dataclass
class NetworkStudy:
    """The networks of independent realizations (:func:`network_study`): the tunnelling
    ``lengths``, the ``fractions`` of the realizations, their ``critical_gaps`` ``(realization,
    axis)`` and the decimal logarithms ``log10`` ``(realization, length, axis)`` of their
    conductivities."""

    lengths: np.ndarray
    fractions: np.ndarray
    critical_gaps: np.ndarray
    log10: np.ndarray
    names: list[str] = field(default_factory=list)

    @property
    def realizations(self) -> int:
        return len(self.fractions)

    def critical_gap(self, axis: int | None = None) -> tuple[float, float]:
        """The mean critical gap, along an ``axis`` or over the three, and its standard error
        over the realizations."""
        return _mean(self.critical_gaps if axis is None else self.critical_gaps[:, [axis]])

    def decades(self, index: int = 0, axis: int | None = None) -> tuple[float, float]:
        """The mean of ``log10 σ`` at the tunnelling length of that ``index``, along an ``axis``
        or over the three, and its standard error over the realizations."""
        values = self.log10[:, index]
        return _mean(values if axis is None else values[:, [axis]])

    def rows(self) -> list[dict]:
        """A row per tunnelling length: the mean critical gap and ``log10 σ``, with their
        standard errors, over the axes and along each."""
        out = []
        for k, length in enumerate(self.lengths):
            row = {"tunnelling_length": float(length), "fraction": float(self.fractions.mean()),
                   "realizations": self.realizations}  # fmt: skip
            row["critical_gap"], row["critical_gap_error"] = self.critical_gap()
            row["log10_conductivity"], row["log10_conductivity_error"] = self.decades(k)
            for a, name in enumerate(_AXES):
                row[f"critical_gap_{name}"] = self.critical_gap(a)[0]
                row[f"log10_conductivity_{name}"] = self.decades(k, a)[0]
            out.append(row)
        return out


def _mean(values: np.ndarray) -> tuple[float, float]:
    """The mean of the means of the rows and its standard error (nan for a row alone)."""
    each = np.asarray(values, dtype=float).mean(axis=1)
    error = float(np.std(each, ddof=1) / math.sqrt(len(each))) if len(each) > 1 else math.nan
    return float(each.mean()), error


def network_study(model, domain: Domain, lengths, *, realizations: int = 10, seed: int = 0,
                  conductance=1.0, phases=None, drop: float = 1e-6,
                  progress=None) -> NetworkStudy:  # fmt: skip
    """The critical gaps and the conductivities, at the tunnelling ``lengths``, of independent
    ``realizations`` of a ``model`` in a ``domain`` (or of several models in the same box, whose
    particles join in one network). ``progress``: called with the part done."""
    models = list(model) if isinstance(model, Sequence) else [model]
    if not all(isinstance(m, Model) for m in models):
        raise TypeError("network_study: a model, or several")
    lengths = np.atleast_1d(np.asarray(lengths, dtype=float))
    if not (lengths.size and np.all(lengths > 0)):
        raise ValueError("lengths: positive tunnelling lengths")
    if realizations < 1:
        raise ValueError("realizations: 1 or more")
    gaps = np.zeros((realizations, 3))
    logs = np.zeros((realizations, lengths.size, 3))
    fractions = np.zeros(realizations)
    names: list[str] = []
    for r in range(realizations):
        checkpoint()
        made = [m.generate(domain, derive_seed(seed, r, k)) for k, m in enumerate(models)]
        network = ParticleNetwork(made if len(made) > 1 else made[0], phases=phases)
        names = network.kind_names
        fractions[r] = network.volume_fraction
        gaps[r] = network.critical_gaps()
        for k, length in enumerate(lengths):
            logs[r, k] = network.conductivity(length, conductance=conductance, drop=drop).log10
        if progress is not None:
            progress((r + 1) / realizations)
    return NetworkStudy(lengths, fractions, gaps, logs, names)
