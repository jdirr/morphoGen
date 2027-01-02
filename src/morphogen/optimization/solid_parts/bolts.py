"""Parts held and loaded by bolts: the bolts of a part and what it carries on them, turned into a
part to design (:func:`bolted_part`), the forces that its bores bear (:func:`bolt_forces`) and
the bores of a finished CAD body found again (:func:`find_bore`).

A bolt (:class:`Fastener`) has a ``location``, a ``direction`` from its head to its thread and a
``size`` among :data:`BOLTS`. It is ``threaded`` in the part, which is then on the thread side of
its location, or passes through it, and the part is on the head side. What the part carries
(:class:`Component`) is a mass at its centre of gravity on a few bolts of its own.

**Units.** Millimetres, MPa and newtons; the masses in kilograms and the densities in kg/m³, as
data sheets give them; the accelerations in mm/s².

Example (a plate held by two M4 screws that carries 0.2 kg under it on two
threads, at 30 g along z)::

    fixed = [Fastener("A", [0, 0, 6], [0, 0, -1], False, "M4"),
             Fastener("B", [60, 0, 6], [0, 0, -1], False, "M4")]
    own = tuple(Fastener(name, [x, 30, 6], [0, 0, 1], True, "M4") for name, x in
                (("C", 10), ("D", 50)))
    part = bolted_part(fixed, [Component("camera", 0.2, [30, 30, -15], own)],
                       {"young": 70e3, "poisson": 0.33, "density": 2700},
                       {"z": [0, 0, -30 * 9806.65]}, 1.0,
                       upper=(None, None, 20.0))
    design = SolidPartOptimization(part, "mass", limits={"frequency": 200.0}).run()
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The length of full thread that a threaded bore needs, in nominal diameters
THREAD = 1.5
_INCH = 25.4
#: The bolts, by size: the nominal diameter, the least holes of a normal and of a loose fit
#: (ASME B18.2.8) and the largest head of a socket head cap screw (ASME B18.3, ISO 4762), in mm;
#: None for those that these standards do not give (#12)
BOLTS = {
    **{size: tuple(None if d is None else round(d * _INCH, 6) for d in inches)
       for size, inches in {
           "#0": (0.060, 0.076, 0.094, 0.096),
           "#2": (0.086, 0.102, 0.116, 0.140),
           "#4": (0.112, 0.128, 0.144, 0.183),
           "#5": (0.125, 0.156, 0.172, 0.205),
           "#6": (0.138, 0.170, 0.185, 0.226),
           "#8": (0.164, 0.196, 0.213, 0.270),
           "#10": (0.190, 0.221, 0.238, 0.312),
           "#12": (0.216, None, None, None),
           "1/4": (0.250, 0.281, 0.297, 0.375),
           "5/16": (0.3125, 0.344, 0.359, 0.469),
           "3/8": (0.375, 0.406, 0.422, 0.562),
           "7/16": (0.4375, 0.469, 0.484, 0.656),
           "1/2": (0.500, 0.562, 0.609, 0.750),
       }.items()},
    "M2": (2.0, 2.4, 2.6, 3.8),
    "M2.5": (2.5, 2.9, 3.1, 4.5),
    "M3": (3.0, 3.4, 3.6, 5.5),
    "M4": (4.0, 4.5, 4.8, 7.0),
    "M5": (5.0, 5.5, 5.8, 8.5),
    "M6": (6.0, 6.6, 7.0, 10.0),
    "M8": (8.0, 9.0, 10.0, 13.0),
    "M10": (10.0, 11.0, 12.0, 16.0),
    "M12": (12.0, 13.5, 14.5, 18.0),
}  # fmt: skip


@dataclass(frozen=True)
class Fastener:
    """A bolt of a part: its ``name``, its ``location``, the vector ``direction``
    from its head to its thread (made of unit length), whether it is ``threaded`` in the part (it
    passes through the part otherwise) and its ``size``."""

    name: str
    location: np.ndarray
    direction: np.ndarray
    threaded: bool
    size: str

    def __post_init__(self):
        if self.size not in BOLTS:
            raise ValueError(f"{self.name}: a bolt of size {', '.join(BOLTS)}, not {self.size!r}")
        if self.hole is None:
            raise ValueError(f"{self.name}: no clearance hole is known for a bolt of size "
                             f"{self.size}")  # fmt: skip
        direction = np.asarray(self.direction, dtype=float)
        length = float(np.linalg.norm(direction))
        if not length > 0.0:
            raise ValueError(f"{self.name}: direction: a nonzero vector")
        object.__setattr__(self, "location", np.asarray(self.location, dtype=float))
        object.__setattr__(self, "direction", direction / length)

    @property
    def nominal(self) -> float:
        return BOLTS[self.size][0]

    @property
    def hole(self) -> float:
        """The diameter of its hole in the part: nominal for a thread, a normal fit for a
        clearance."""
        return BOLTS[self.size][0 if self.threaded else 1]

    @property
    def head(self) -> float | None:
        """The diameter of its head (None for a size whose head is not known)."""
        return BOLTS[self.size][3]

    @property
    def side(self) -> np.ndarray:
        """The unit vector from its location into the part."""
        return self.direction if self.threaded else -self.direction


@dataclass(frozen=True)
class Component:
    """What a part carries: its ``name``, its ``mass`` (kg), its centre of gravity
    (``position``) and the ``fasteners`` that hold it."""

    name: str
    mass: float
    position: np.ndarray
    fasteners: tuple[Fastener, ...]

    def __post_init__(self):
        object.__setattr__(self, "position", np.asarray(self.position, dtype=float))
        object.__setattr__(self, "fasteners", tuple(self.fasteners))


@dataclass
class Bore:
    """The hole of a design on the axis of a bolt: its ``diameter``, its CAD ``faces`` and,
    at angles around the axis, where it begins and ends along it (``start``, ``stop``: the
    distances from the location of the bolt into the part) and the length of its wall
    between the last beginning and the first end (``wall``). ``off``: how far from the location
    the part begins on the axis, over half of the turn: where the bore does, or the flat face around
    it where its edge is broken or a relief stands before it. ``seat``: where a head stands along
    the axis, the end of the bore or, past its broken edge, the flat face around it, which has an
    opening of diameter ``mouth`` (infinite without such a face)."""

    diameter: float
    faces: tuple[int, ...]
    start: np.ndarray = field(repr=False)
    stop: np.ndarray = field(repr=False)
    wall: np.ndarray = field(repr=False)
    off: float = 0.0
    seat: float = 0.0
    mouth: float = 0.0

    @property
    def depth(self) -> float:
        """The length along which its wall is whole all around."""
        return float(self.wall.min())


def _generators(angle: np.ndarray, along: np.ndarray, count: int = 90) -> tuple:
    """The parts of ``count`` generators of a cylinder that lie in its triangles, given by
    the angles and the positions along the axis of their corners (m x 3): their bounds
    (m x count), NaN where a generator misses a triangle."""
    turn = 2.0 * np.pi
    first = angle[:, :1]
    angle = first + (angle - first + np.pi) % turn - np.pi  # each triangle in one piece
    low = angle.min(axis=1, keepdims=True)
    at = low + (turn * (np.arange(count) + 0.377) / count - low) % turn  # (m x count)
    bounds = np.full((2, *at.shape), np.nan)
    for i in range(3):
        a, b = angle[:, i, None], angle[:, (i + 1) % 3, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (at - a) / (b - a)
            s = along[:, i, None] + t * (along[:, (i + 1) % 3] - along[:, i])[:, None]
        s = np.where((t >= 0.0) & (t <= 1.0), s, np.nan)
        bounds[0], bounds[1] = np.fmin(bounds[0], s), np.fmax(bounds[1], s)
    return bounds[0], bounds[1]


def _around(points: np.ndarray, radius: float, count: int = 90) -> np.ndarray:
    """Whether the triangles of a plane (m x 3 x 2) are met within a ``radius`` of the origin, in
    each of the ``count`` directions of the generators."""
    at = 2.0 * np.pi * (np.arange(count) + 0.377) / count
    way = np.stack([np.cos(at), np.sin(at)], axis=1)
    first, edge = points[:, :, None], (np.roll(points, -1, axis=1) - points)[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = way[:, 0] * first[..., 1] - way[:, 1] * first[..., 0]
        t = t / (way[:, 1] * edge[..., 0] - way[:, 0] * edge[..., 1])
        far = np.sum(way * (first + t[..., None] * edge), axis=-1)
    return np.any((t >= 0.0) & (t <= 1.0) & (far >= 0.0) & (far <= radius), axis=(0, 1))


def _whole_length(low: np.ndarray, high: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """The length of the union of intervals (m x count) between two bounds, for each of the
    ``count`` generators."""
    out = np.zeros(low.shape[1])
    for k in range(low.shape[1]):
        own = ~np.isnan(low[:, k])
        a = np.clip(low[own, k], lower, upper)
        b = np.clip(high[own, k], lower, upper)
        order = np.argsort(a)
        reached = lower
        for i in order:
            out[k] += max(b[i] - max(a[i], reached), 0.0)
            reached = max(reached, b[i])
    return out


def find_bore(body, fastener: Fastener) -> Bore | None:
    """The bore of a design (:class:`~morphogen.io.cad.CadBody`, in millimetres) for a bolt:
    the faces of a cylinder on its axis, hollow, between its nominal diameter and a loose fit,
    nearest to its location (within five diameters); None without one. That of a thread has the
    nominal diameter: a wider one before it is a relief, and is the bore only when it is alone."""
    v = np.asarray(body.surface.vertices)[np.asarray(body.surface.faces)] - fastener.location
    axis = fastener.side
    along = v @ axis
    radial = v - along[..., None] * axis
    radius = np.linalg.norm(radial, axis=2)
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    outward = np.einsum("ij,ij->i", normal, radial.mean(axis=1))
    nominal, _, loose, _ = BOLTS[fastener.size]
    loose = loose or nominal
    # of each face: its mean radius, the largest distance to it and to the location along the axis,
    # and whether it is hollow
    ids, which = np.unique(body.face_ids, return_inverse=True)
    mean = np.bincount(which, radius.mean(axis=1)) / np.bincount(which)
    away, far = np.zeros((2, len(ids)))
    np.maximum.at(away, which, np.abs(radius - mean[which, None]).max(axis=1))
    np.maximum.at(far, which, np.abs(along).max(axis=1))
    # (a direction given with three decimals is less than a thousandth of a radian away)
    round_ = (away <= 2e-3 * mean + 1e-3 * (1.0 + far)) & (np.bincount(which, outward) < 0.0)
    fits = (0.995 * nominal <= 2.0 * mean) & (2.0 * mean <= 1.01 * loose)
    near = []
    for k in np.flatnonzero(round_ & fits & np.isin(ids, body.boundary_faces)):
        own = which == k
        low, high = float(along[own].min()), float(along[own].max())
        near.append((max(low, -high, 0.0), low, high, float(mean[k]), int(ids[k])))
    own = [c for c in near if c[0] <= 5.0 * nominal]
    if fastener.threaded:
        own = [c for c in own if 2.0 * c[3] <= 1.01 * nominal] or own
    if not own:
        return None
    _, low, high, r, face = min(own)
    faces, slack = {face}, 0.05 * nominal
    grown = True
    while grown:  # the other faces of the same cylinder that touch it
        grown = False
        for _, a, b, other, k in near:
            if k not in faces and abs(other - r) <= 2e-3 * r and a <= high + slack and (
                b >= low - slack
            ):  # fmt: skip
                faces.add(k)
                low, high, grown = min(low, a), max(high, b), True
    own = np.isin(body.face_ids, list(faces))
    e1 = np.linalg.svd(axis[None])[2][1]
    across = np.stack([radial @ e1, radial @ np.cross(axis, e1)], axis=-1)
    lows, highs = _generators(np.arctan2(across[own, :, 1], across[own, :, 0]), along[own])
    if np.any(np.all(np.isnan(lows), axis=0)):  # not closed around the bolt: a notch
        return None
    start, stop = np.nanmin(lows, axis=0), np.nanmax(highs, axis=0)
    wall = _whole_length(lows, highs, float(start.max()), float(stop.min()))
    # the flat faces close to the axis and square to it: those of the mount, and that of the head
    edge, height = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)  # nearest to the axis
    np.minimum.at(edge, which, radius.min(axis=1))
    nearest = radius <= edge[which, None] + 1e-6
    np.maximum.at(height, which, np.where(nearest, along, -np.inf).max(axis=1))
    facing, size = np.bincount(which, normal @ axis), np.linalg.norm(normal, axis=1)
    flat = (np.abs(facing) >= (1.0 - 5e-7) * np.bincount(which, size)) & (edge <= nominal)
    level = 2e-3 * r + 1e-3  # (what a thousandth of a radian lifts across the bore)
    first = start  # where the part begins at each angle: its wall, or a flat face before it
    for k in np.flatnonzero(flat & (facing < 0.0)):
        closer = _around(across[which == k], nominal) & (np.abs(height[k]) < np.abs(first))
        first = np.where(closer, height[k], first)
    off = abs(float(np.median(first)))
    square = np.ptp(stop) < level  # (a head stands on the highest point of a flat face)
    seat, mouth = float(stop.max() if square else stop.min()), 2.0 * r
    rim = (np.abs(along - seat) < level) & (np.abs(radius - r) < level)
    around = np.unique(which[rim.any(axis=1) & ~own])
    if square and len(around) and not flat[around].any():  # its edge is broken
        past = np.flatnonzero(flat & (facing > 0.0) & (height > seat))
        past = past[height[past] < height[past].min(initial=np.inf) + level]  # (pieces of a plane)
        seat, mouth = min(((float(height[k]), 2.0 * float(edge[k])) for k in past),
                          key=lambda found: found[1], default=(seat, np.inf))  # fmt: skip
    return Bore(2.0 * r, tuple(sorted(faces)), start, stop, wall, off, seat, mouth)


def _lengths(bolts, depth) -> dict:
    """The length of the bore of each bolt, by its name (see :func:`bolted_part`)."""
    given = dict(depth) if isinstance(depth, dict) else {}
    return {f.name: float(given.get(f.name, 3.0 * f.nominal if depth is None or given else depth))
            for f in bolts}  # fmt: skip


def bolt_forces(components, cases, depth=None) -> dict[str, dict[str, np.ndarray]]:
    """The force (N) that each bolt of the ``components`` puts on its bore in each load case, by the
    names of the ``cases`` (a mapping to their accelerations, mm/s²) and of the bolts: the share
    that a connection that adds no stiffness gives it, which depends on the places and the lengths
    of the bores (``depth``, as :func:`bolted_part`) and not on the shape of the part. The moment
    about the middle of a bore is left out: that of the force times some tenths of a millimetre for
    M4 bolts 60 mm apart, but all of the moment of the load about the line of two bolts or more, or
    about a single one (:func:`bolted_part` puts it on the piece of ``only``)."""
    return {name: {k: force for k, (force, _, _) in found.items()}
            for name, found in _bolt_loads(components, cases, depth).items()}  # fmt: skip


def _bolt_loads(components, cases, depth=None) -> dict[str, dict[str, tuple]]:
    """The force of each bolt on its bore (:func:`bolt_forces`), its moment about the middle of
    the bore (N mm) and this middle."""
    long = _lengths([f for c in components for f in c.fasteners], depth)
    out: dict = {}
    for name, acceleration in cases.items():
        found = out[name] = {}
        for c in components:
            radius = np.array([0.5 * f.hole for f in c.fasteners])
            length = np.array([long[f.name] for f in c.fasteners])
            axes = np.array([f.side for f in c.fasteners])
            area = radius * length
            middle = np.array([f.location for f in c.fasteners]) + 0.5 * length[:, None] * axes
            centre = area @ middle / area.sum()
            arm = middle - centre
            across = 0.5 * radius**2 + length**2 / 12.0  # the inertia of a cylinder, by its area
            own = across + (arm**2).sum(axis=1)
            inertia = (area @ own) * np.eye(3) - np.einsum("k,ki,kj->ij", area, arm, arm)
            inertia += np.einsum("k,ki,kj->ij", area * (radius**2 - across), axes, axes)
            force = c.mass * 1e-3 * np.asarray(acceleration, dtype=float)
            turn = np.linalg.solve(inertia, np.cross(c.position - centre, force))
            shares = area[:, None] * (force / area.sum() + np.cross(turn, arm))
            # (each bore: the traction turn × y about its middle)
            moments = area[:, None] * (
                across[:, None] * turn + ((radius**2 - across) * (axes @ turn))[:, None] * axes
            )
            for f, share, moment, place in zip(c.fasteners, shares, moments, middle, strict=True):
                force, about, _ = found.get(f.name, (0.0, 0.0, None))
                found[f.name] = (force + share, about + moment, place)
    return out


def _bore_loads(name: str, force, moment, middle, radius: float) -> list[dict]:
    """The conditions that put a ``force`` and a ``moment`` about its ``middle`` on a bore: the
    force there, and two forces that make the couple."""
    out = [{"type": "force", "name": name, "names": [name], "value": force.tolist(),
            "at": middle.tolist()}]  # fmt: skip
    size = np.linalg.norm(moment)
    if size > 1e-9 * radius * max(np.linalg.norm(force), 1e-300):
        arm = np.linalg.svd(moment[None])[2][1]  # a direction across the moment
        pull = np.cross(moment, arm) / (2.0 * radius)
        out += [{"type": "force", "name": f"{name} couple {k}", "names": [name],
                 "value": (sign * pull).tolist(), "at": (middle + sign * radius * arm).tolist()}
                for k, sign in ((1, 1.0), (2, -1.0))]  # fmt: skip
    return out


def _box(bolts, lengths: dict, widths: dict, margin: float, lower, upper) -> tuple:
    """The lowest and the highest corner of the box of a part, and the voids behind the planes of
    its ``bolts``, whose bosses have the ``lengths`` and the radii ``widths``, by their names."""
    steps = np.linspace(0.0, 1.0, 25)[:, None]
    bosses = np.array([f.location + steps * lengths[f.name] * f.side for f in bolts])
    radii = np.array([widths[f.name] for f in bolts])[:, None]
    sides = np.sqrt(np.maximum(1.0 - np.array([f.side for f in bolts]) ** 2, 0.0))
    around = np.maximum(margin, radii * sides)  # (a margin under the radius of a boss cuts none)
    low = (bosses.min(axis=1) - around).min(axis=0)
    high = (bosses.max(axis=1) + around).max(axis=0)
    voids, crossed = [], []
    others = np.array([g.location + 1e-2 * g.side for g in bolts])  # (each just inside the part)
    for f in bolts:  # its plane ends the part, where no other bolt stands behind
        axis = int(np.argmax(np.abs(f.side)))
        if np.any((others - f.location) @ f.side < -1e-3):
            crossed.append(f)
        elif abs(f.side[axis]) < 1.0 - 1e-9:
            voids.append({"type": "void", "beyond": {"point": f.location.tolist(),
                                                     "normal": (-f.side).tolist()}})  # fmt: skip
        else:
            crossed.append(f)  # (by a corner given by hand)
            if f.side[axis] > 0:
                low[axis] = max(low[axis], f.location[axis])
            else:
                high[axis] = min(high[axis], f.location[axis])
    for name, given, corner in (("lower", lower, low), ("upper", upper, high)):
        if given is not None:
            if len(given) != 3:
                raise ValueError(f"{name}: x, y and z (mm), None for those left to the bolts")
            corner[:] = [c if v is None else float(v) for v, c in zip(given, corner, strict=True)]
    for f in crossed:  # past the sides of the box, and clear of the bosses that stand there
        if np.minimum(f.side * low, f.side * high).sum() > f.location @ f.side - 1e-3:
            continue
        along = (bosses - f.location) @ f.side
        away = np.linalg.norm(bosses - f.location - along[..., None] * f.side, axis=-1)
        away = np.minimum(0.6 * away, away - radii)
        radius = min([1.5 * margin, *away[along < -1e-3]])
        voids.append({"type": "void", "name": f"behind {f.name}",
                      "cylinder": {"center": f.location.tolist(), "axis": f.side.tolist(),
                                   "radius": max(radius, widths[f.name]), "to": 0.0}})  # fmt: skip
    return low, high, voids


def bolted_part(
    fixed,
    components,
    material: dict,
    cases: dict | None,
    voxel: float,
    *,
    obstacles=None,
    margin: float = 10.0,
    lower=None,
    upper=None,
    depth=None,
    wall: float = 0.4,
    thread_wall: float | None = None,
    runout: float = 0.0,
    fillet: float = 0.0,
    only=None,
    zones=(),
):
    """The part to design that the bolts ``fixed`` hold and that carries the ``components``
    (:class:`~morphogen.optimization.solid_parts.part.SolidPart`, in MPa, mm and t/mm³): a box of
    voxels of about ``voxel``, that goes a ``margin`` past the axes and the ends of their bosses, up
    to the planes on which they are mounted (or from the corner ``lower`` to ``upper``, None for the
    axes left to it). ``material``: its ``young``, ``poisson`` and ``density``; ``cases``: the
    accelerations of the load cases by their names, that act on the part and on what it carries
    (None without loads, for its frequencies alone); ``obstacles``: a CAD file of the volumes to
    keep out of.

    Each bolt has its boss, always solid, of the radius of its head plus ``wall``, over a length
    ``depth`` from its location (a number, or a mapping of the names of the bolts; by default 3
    nominal diameters), and its bore, never solid; the way of the heads and of their tools beyond
    the bosses of the bolts that pass through, the ``obstacles`` and what lies behind the planes of
    the bolts are not to design either; ``zones`` adds others. Where other bolts stand behind the
    plane of one (on a step, or on a wall beside it), or a corner given by hand passes it, the box
    goes on, and only the place around this bolt is kept free behind its plane: within one and a
    half times ``margin`` of its axis, or 0.6 of the way to the axes of the bosses that stand there,
    clear of these bosses. A part without a voxel of a boss is refused. The bores of the bolts
    ``fixed`` are held, and each component is a mass on its own bolts. ``thread_wall``: the least
    thickness around a threaded bore, in the place of the width of its head; ``runout``: how much
    deeper than its boss its bore goes, for the end of the tap. ``fillet``: the radius of the one
    left around the seat of each head, by a way wider by as much, whose edge is round.

    ``only``, the names of some of the bolts: the piece of the part that joins these alone, such as
    a tab between a screw and a bore of the component beside it. Its loads are the forces that its
    bores bear (:func:`bolt_forces`, whose shares follow the ``depth`` of all of them) and their
    moments, and it carries no mass: a limit on its frequency would mean nothing."""
    from morphogen.optimization.solid_parts.part import SolidPart

    fixed, components, zones = tuple(fixed), tuple(components), tuple(zones)
    bolts = fixed + tuple(f for c in components for f in c.fasteners)
    if isinstance(depth, dict) and (unknown := sorted(set(depth) - {f.name for f in bolts})):
        raise ValueError(f"depth: no bolt named {', '.join(unknown)}")
    long_of = _lengths(bolts, depth)
    if only is not None:
        if unknown := sorted(set(only) - {f.name for f in bolts}):
            raise ValueError(f"only: no bolt named {', '.join(unknown)}")
        if not cases:
            raise ValueError("only: with the load cases, for the forces that its bores bear")
        bolts = [f for f in bolts if f.name in only]
        if not any(f in fixed for f in bolts) or all(f in fixed for f in bolts):
            raise ValueError("only: a bolt that fixes the part and one of a component at least")
    widths = {}  # (the largest heads of these screws are 1.5 diameters wide)
    for f in bolts:
        widths[f.name] = 0.5 * (f.head or 1.5 * f.nominal) + wall
        if f.threaded and thread_wall is not None:
            widths[f.name] = 0.5 * f.hole + thread_wall
    low, high, planes = _box(bolts, long_of, widths, margin, lower, upper)
    if not np.all(high - low > 0):
        raise ValueError(f"the planes of the bolts leave no box from {low.tolist()} to "
                         f"{high.tolist()} (mm): give its corners, lower and upper")  # fmt: skip
    reach = float(np.linalg.norm(high - low)) + 1.0
    solid, void = [], []
    for f in bolts:
        long = long_of[f.name]
        axis = {"center": f.location.tolist(), "axis": f.side.tolist()}
        wide = {**axis, "radius": widths[f.name]}
        solid.append({"type": "solid", "name": f"boss {f.name}",
                      "cylinder": {**wide, "from": 0.0, "to": long}})  # fmt: skip
        if not f.threaded:
            way = {**wide, "from": long}
            if fillet:
                way.update(radius=wide["radius"] + float(fillet), round=float(fillet))
            else:
                way["to"] = long + reach
            void.append({"type": "void", "name": f"path {f.name}", "cylinder": way})
        void.append({"type": "void", "name": f.name,
                     "cylinder": {**axis, "radius": 0.5 * f.hole, "from": -reach,
                                  "to": long + (runout if f.threaded else 0.0)}})  # fmt: skip
    if obstacles is not None:
        void.insert(0, {"type": "void", "name": "obstacles", "file": str(obstacles)})
    held = [f.name for f in fixed if f in bolts]
    conditions = [{"type": "fixed", "name": "bolts", "names": held}]
    for c in components if only is None else ():
        own = [f.name for f in c.fasteners]
        conditions.append({"type": "mass", "name": c.name, "value": c.mass * 1e-3,
                           "at": c.position.tolist(), "names": own})  # fmt: skip
    acting = {name: [{"type": "gravity", "value": np.asarray(a, dtype=float).tolist()}]
              for name, a in (cases or {}).items()}  # fmt: skip
    if only is not None:
        holes = {f.name: 0.5 * f.hole for f in bolts}
        for name, loads in _bolt_loads(components, cases, long_of).items():
            for k in (k for k in loads if k in only):
                acting[name] += _bore_loads(k, *loads[k], holes[k])
    size = high - low
    shape = np.maximum(np.round(size / float(voxel)), 1).astype(int)
    part = SolidPart(size, shape, conditions, young=material["young"],
                     poisson=material["poisson"], density=material["density"] * 1e-12,
                     cases=acting or None, zones=[*zones, *solid, *planes, *void],
                     origin=low)  # fmt: skip
    lost = [f.name for k, f in enumerate(bolts, len(zones))
            if not np.any(part.solid & (part.zone == k))]  # fmt: skip
    if lost:
        raise ValueError(f"the part holds nothing of the boss of {', '.join(lost)}: its corners "
                         "(lower, upper), the obstacles or the place behind another bolt cut it "
                         "off, or the voxels are too large")  # fmt: skip
    return part


__all__ = [
    "BOLTS",
    "THREAD",
    "Bore",
    "Component",
    "Fastener",
    "bolt_forces",
    "bolted_part",
    "find_bore",
]
