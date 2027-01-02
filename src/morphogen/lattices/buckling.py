"""The linear buckling of finite lattice structures of struts, and the level of their
hierarchy at which each mode buckles: the structure as a whole (global buckling), the
members of one of its levels, or its struts, in the bulk or near its boundaries
(theory.md §218).

**The frame.** A :class:`StrutFrame` holds the struts of a finite structure (their nodes,
radii, bores for tubes and materials), its rigid nodes (``links``: nodes that move with a
master node as a rigid body, the end plates of a column or the joints of a hierarchical
lattice), and the levels of its members above its struts (:class:`Level`): the structure
as a whole first, then, for a hierarchical structure, the members of each level, each
made of struts of the levels below (:mod:`morphogen.lattices.hierarchy`). Each strut is cut
into ``elements`` Timoshenko beams of circular section (solid or tubes; Cowper's shear
coefficient) or of rectangular section (``flats``: the walls of a printed or extruded
lattice, a thickness and a depth, theory.md §495), its stiffened ends at its joints as in
:mod:`morphogen.lattices.analysis`
(``penalized``: beams of the radius ``f r``; ``rigid``: of :data:`RIGID_FACTOR` times it;
``none``).

**Buckling.** The linear static analysis under the conditions of
:mod:`morphogen.lattices.conditions` gives the axial force ``N`` of each beam; the
critical factors ``λ`` of these loads are the eigenvalues of ``(K_e + λ K_g(N)) φ = 0``
on the free degrees of freedom, ``K_g`` the consistent geometric stiffness of the
Timoshenko beams (:func:`morphogen.homogenization.frames.space_beam_matrices`). Below
:data:`DENSE_LIMIT` degrees of freedom they are solved densely; above, the largest ``μ =
1/λ`` of ``−K_g φ = μ K_e φ`` is estimated by a few steps of Lanczos on ``K_e⁻¹ K_g``
(its Ritz value lies below it: ``1/μ`` above the least factor), then the factors next to
``σ`` = :data:`SHIFT` ``/ μ`` are found by the shift and invert of the buckling mode,
``(K_e + σ K_g)⁻¹ K_e`` (Grimes, Lewis & Simon 1994), which resolves the clusters of the
modes of the struts of a lattice. The rigid nodes are eliminated: ``u = T q``, a slave
moving by ``u_m + θ_m × (x − x_m)`` and turning by ``θ_m``.

**The level of a mode.** Each member of a level (the structure, the members of a
hierarchical level, a strut) has two ends (nodes, or the faces of the structure); in a
mode, the motion of a straight member that follows its ends — the translations of its ends
interpolated along it, the rotation of its chord and the twist of its ends about its
axis — leaves at each of its nodes a deviation ``d``, and its score is ``ψ = max |d| / L``,
``L`` its length: the slope of its bow, comparable from one level to the next. A member
is measured at the ends of the members of the next level that it holds (the nodes of a
lattice for the structure; all the nodes of its beams for a strut), so that the bow of
those between their ends is theirs, not its own. The level whose members bow the most,
``ψ_ℓ = max ψ`` over its members, governs the mode: the structure (global buckling), the
members of a level, or the struts (local buckling); ``ψ_ℓ² / Σ ψ²`` are the shares of the
levels, and a second level of a share of at least :data:`INTERACTION` couples with the
first (an interaction of modes). The modes whose factors lie within :data:`CLUSTER` of
each other are read together, for any combination of them is a mode.

**Where it lies.** The members of the governing level weighted by ``ψ²`` (for a local
mode), or the struts weighted by the elastic energy of the mode (for a global one, along
the axis only), say where the mode lies: the share ``s`` of the weight within the
boundary layers (one cell, :attr:`StrutFrame.cell`) of the ends of the structure, of its
lateral faces (the boundary of the convex hull of its section) or of both, against the
share ``f`` of the members there. It is localized there when ``s`` is at least
:data:`LOCAL_SHARE` and ``(s − f) / (1 − f)`` at least :data:`CONCENTRATION`: near the
``ends``, at the lateral ``faces``, at the ``edges`` (the rims of the end faces); in the
core when ``s ≤ f / 2`` at the faces; ``inside`` it when the span along the axis that holds
:data:`SPAN` of the weight is shorter than :data:`SPREAD` of its length, else
``throughout`` it (:class:`ModeReport`).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen._sparse import spd_lu
from morphogen.lattices.analysis import local_axes, shear_coefficients, strut_materials
from morphogen.lattices.conditions import NodeSelection, loads_of
from morphogen.lattices.joints import END_FRACTION, JOINTS, PENALTY_FACTOR, joint_lengths

#: The factor of the radius of the ends of the struts at ``rigid`` joints in the buckling
#: model (their bending stiffness 10⁴ times that of the strut)
RIGID_FACTOR = 10.0
#: The free degrees of freedom up to which the eigenproblem is solved densely
DENSE_LIMIT = 1500
#: The shift of the sparse eigensolver, a fraction of the estimate of the least factor
SHIFT = 0.95
#: The share of the weight of a mode that makes it localized in a region
LOCAL_SHARE = 0.6
#: The concentration ``(s − f) / (1 − f)`` of the weight of a mode in a region (``s`` its
#: share of the weight, ``f`` the share of the members there: 0 when the weight is spread
#: as the members, 1 when it is all there) from which the mode is localized there
CONCENTRATION = 0.5
#: The part of the weight of a mode whose span along the axis is reported
SPAN = 0.9
#: The length of that span (a fraction of the structure) below which a mode is localized
#: inside the structure, not spread throughout it
SPREAD = 0.5
#: The width of the boundary layers, in cells (:attr:`StrutFrame.cell`)
BOUNDARY = 1.0
#: Where a mode lies (:class:`ModeReport`): ``edges`` near the ends and at the lateral
#: faces at once (the rims of the end faces)
PLACES = ("global", "edges", "ends", "faces", "throughout", "inside")
#: modes whose factors differ relatively by less than this make one cluster; the modes of a
#: cluster mix freely, their places are read together
CLUSTER = 0.005
#: the share of a second level from which a mode couples the two (an interaction of modes)
INTERACTION = 0.25


# -- the frame ---------------------------------------------------------------------------------


@dataclass
class Level:
    """A level of the members of a structure: its ``name``, the member that holds each
    strut of the frame (``member``, -1 for none) and the two ends of each member
    (``ends``: pairs of arrays of nodes of the frame — one node for a member that ends at
    a node, several for a face)."""

    name: str
    member: np.ndarray
    ends: list

    def __post_init__(self):
        self.member = np.asarray(self.member, dtype=np.int64)
        self.ends = [
            (
                np.atleast_1d(np.asarray(a, dtype=np.int64)),
                np.atleast_1d(np.asarray(b, dtype=np.int64)),
            )
            for a, b in self.ends
        ]
        if len(self.member) and int(self.member.max()) >= len(self.ends):
            raise ValueError(f"level {self.name!r}: a member without its ends")

    @property
    def n_members(self) -> int:
        return len(self.ends)

    @classmethod
    def whole(cls, n_struts: int, start, end, name: str = "structure") -> Level:
        """The structure as one member from the nodes ``start`` to the nodes ``end``."""
        return cls(name, np.zeros(int(n_struts), dtype=np.int64), [(start, end)])


@dataclass
class StrutFrame:
    """The struts of a finite structure to analyse (see the module): ``nodes`` (n x 3),
    ``struts`` (node pairs), their outer ``radii``, ``young``, ``poisson`` and
    ``density`` (one per strut), their ``bores`` (inner radii: tubes; None: solid), the
    rigid nodes (``links``: pairs ``(master, slaves)``), the ``levels`` of its members above
    its struts (the structure as a whole first; the struts are the last level, implicit),
    the width of the boundary layers (``cell``, a length; None: the median length of the
    struts), the ``base`` whose nodes and struts the selections of the conditions read (a
    :class:`~morphogen.lattices.structure.LatticeStructure` whose nodes are the first of
    the frame; None: the frame) and ``metadata``.

    ``flats``: the flat struts, of rectangular section: the thickness and the depth of each
    (m x 2, or one pair for all; a row of NaN for a round strut; None: all round), the depth
    along ``across`` (a direction for all or one per strut, of which the part normal to the
    strut counts; by default z, the walls of a lattice drawn in the plane x y). The radius of
    a flat strut is half its thickness, whatever ``radii`` holds there (None when all are
    flat): that which its joints read, in the plane where it is thin."""

    nodes: np.ndarray
    struts: np.ndarray
    radii: np.ndarray
    young: np.ndarray
    poisson: np.ndarray
    density: np.ndarray
    bores: np.ndarray | None = None
    links: list = field(default_factory=list)
    levels: list = field(default_factory=list)
    cell: float | None = None
    base: object = None
    metadata: dict = field(default_factory=dict)
    flats: np.ndarray | None = None
    across: np.ndarray | None = None

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float).reshape(-1, 3)
        self.struts = np.asarray(self.struts, dtype=np.int64).reshape(-1, 2)
        m = len(self.struts)
        if self.radii is None:
            self.radii = np.nan
        for name in ("radii", "young", "poisson", "density"):
            setattr(
                self,
                name,
                np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (m,)).copy(),
            )
        if self.bores is not None:
            self.bores = np.broadcast_to(np.asarray(self.bores, dtype=float), (m,)).copy()
            if np.any(self.bores < 0) or np.any(self.bores >= self.radii):
                raise ValueError("bores: the inner radii of tubes, in [0, radius)")
        if m and (self.struts.min() < 0 or self.struts.max() >= len(self.nodes)):
            raise ValueError("struts: pairs of indices of the nodes")
        self._set_flats()
        if not np.all(self.radii > 0) or np.any(self.young <= 0):
            raise ValueError("struts: positive radii and Young's moduli")
        if np.any(self.poisson <= -1.0) or np.any(self.poisson >= 0.5):
            raise ValueError("struts: Poisson's ratios in (-1, 0.5)")

    def _set_flats(self):
        """The flat struts read: their sides, the unit direction of their depth normal to each
        (NaN for the round ones), their radii half their thickness."""
        if self.flats is None:
            if self.across is not None:
                raise ValueError("across: the direction of the depth of flat struts (flats)")
            return
        m = len(self.struts)
        self.flats = np.broadcast_to(np.asarray(self.flats, dtype=float), (m, 2)).copy()
        flat = np.isfinite(self.flats).any(axis=1)
        if not np.all(self.flats[flat] > 0):  # a NaN in one column alone too
            raise ValueError("flats: a positive thickness and depth (both NaN: a round strut)")
        if self.bores is not None and np.any(self.bores[flat] > 0):
            raise ValueError("bores: of round struts alone")
        way = np.array([0.0, 0.0, 1.0]) if self.across is None else self.across
        way = np.broadcast_to(np.asarray(way, dtype=float), (m, 3)).copy()
        along = self.nodes[self.struts[:, 1]] - self.nodes[self.struts[:, 0]]
        size = np.einsum("ij,ij->i", along, along)
        size = np.where(size > 0, size, 1.0)
        normal = way - (np.einsum("ij,ij->i", way, along) / size)[:, None] * along
        length = np.linalg.norm(normal, axis=1)
        if np.any(length[flat] <= 1e-6 * np.linalg.norm(way[flat], axis=1)):
            raise ValueError("across: the depth of a flat strut is normal to it, not along it")
        self.across = np.full((m, 3), np.nan)
        self.across[flat] = normal[flat] / length[flat, None]
        self.radii[flat] = 0.5 * self.flats[flat, 0]

    @property
    def flat(self) -> np.ndarray:
        """Which struts are flat (a mask)."""
        if self.flats is None:
            return np.zeros(self.n_struts, dtype=bool)
        return np.isfinite(self.flats[:, 0])

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_struts(self) -> int:
        return len(self.struts)

    def areas(self) -> np.ndarray:
        """The area of the section of each strut."""
        bore = 0.0 if self.bores is None else self.bores
        area = np.pi * (self.radii**2 - bore**2)
        if self.flats is not None:
            area = np.where(self.flat, self.flats.prod(axis=1), area)
        return area

    def volume(self) -> float:
        """The volume of the struts between their nodes, what they share there counted for
        each."""
        return float((self.areas() * self.lengths()).sum())

    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.nodes[self.struts[:, 1]] - self.nodes[self.struts[:, 0]], axis=1)

    def boundary_width(self) -> float:
        """The width of the boundary layers: :data:`BOUNDARY` times :attr:`cell`, or the
        median length of the struts."""
        if self.cell is not None:
            return BOUNDARY * float(self.cell)
        return BOUNDARY * float(np.median(self.lengths())) if self.n_struts else 0.0

    def masters(self) -> np.ndarray:
        """The master of each node through the rigid nodes, -1 for a free node (the chains
        of links resolved: a slave of a slave moves with the last master)."""
        out = np.full(self.n_nodes, -1, dtype=np.int64)
        for master, slaves in self.links:
            s = np.atleast_1d(np.asarray(slaves, dtype=np.int64))
            if np.any(s == int(master)):
                raise ValueError("links: a node is not its own master")
            if np.any(out[s] >= 0):
                raise ValueError("links: a node slave of two masters")
            out[s] = int(master)
        for _ in range(self.n_nodes):
            nxt = np.where(out >= 0, out[np.maximum(out, 0)], -1)
            deeper = (out >= 0) & (nxt >= 0)
            if not deeper.any():
                break
            out = np.where(deeper, nxt, out)
        else:  # pragma: no cover - a cycle of links
            raise ValueError("links: a cycle of rigid nodes")
        return out

    def summary(self) -> dict:
        out = {
            "nodes": self.n_nodes,
            "struts": self.n_struts,
            "rigid_nodes": int(sum(1 for _ in self.links)),
            "levels": [level.name for level in self.levels] + ["struts"],
        }
        if self.n_struts:
            out["strut_length"] = [float(self.lengths().min()), float(self.lengths().max())]
            flat = self.flat
            if not flat.all():
                r = self.radii[~flat]
                out["radius"] = [float(r.min()), float(r.max())]
            if flat.any():
                sides = self.flats[flat]
                out["flat_struts"] = int(flat.sum())
                out["thickness"] = [float(sides[:, 0].min()), float(sides[:, 0].max())]
                out["depth"] = [float(sides[:, 1].min()), float(sides[:, 1].max())]
        return out


def _axis_vector(axis) -> np.ndarray:
    if isinstance(axis, str):
        key = axis.lower()
        if key not in ("x", "y", "z"):
            raise ValueError(f"axis: x, y, z or a vector, got {axis!r}")
        return np.eye(3)["xyz".index(key)]
    v = np.asarray(axis, dtype=float).reshape(3)
    if not np.linalg.norm(v) > 0:
        raise ValueError("axis: a non-zero vector")
    return v / np.linalg.norm(v)


def end_faces(nodes, used, axis, tol: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The nodes (among ``used``) on the lowest and on the highest planes normal to
    ``axis`` (within ``tol``, by default 10⁻⁶ of the extent along the axis)."""
    e = _axis_vector(axis)
    used = np.asarray(used, dtype=np.int64)
    s = np.asarray(nodes, dtype=float)[used] @ e
    span = float(np.ptp(s)) if len(s) else 0.0
    if not span > 0:
        raise ValueError("the structure has no extent along its axis")
    t = 1e-6 * span if tol is None else float(tol)
    return used[s <= s.min() + t], used[s >= s.max() - t]


def longest_axis(nodes) -> str:
    """The axis (x, y or z) along which the nodes extend the most."""
    return "xyz"[int(np.argmax(np.ptp(np.asarray(nodes, dtype=float), axis=0)))]


def strut_frame(structure, material=None, *, units=None, axis=None) -> StrutFrame:
    """The frame of a :class:`~morphogen.lattices.structure.LatticeStructure` (its struts,
    radii and the materials of their cells; ``material`` one for all, or a list by index,
    instead) as one level, the structure from its lowest to its highest face along
    ``axis`` (by default the longest), its cells the width of its boundary layers."""
    young, poisson, density = strut_materials(
        structure.material, structure.materials, material, units
    )
    used = np.unique(structure.struts)
    axis = longest_axis(structure.nodes[used]) if axis is None else axis
    start, end = end_faces(structure.nodes, used, axis)
    cell = float(max(np.max(np.diff(e)) for e in structure.edges))
    return StrutFrame(
        structure.nodes.copy(),
        structure.struts.copy(),
        structure.radii,
        young,
        poisson,
        density,
        levels=[Level.whole(structure.n_struts, start, end)],
        cell=cell,
        base=structure,
        metadata={"axis": axis, "source": "lattice structure"},
    )


def as_frame(structure, material=None, *, units=None, axis=None) -> StrutFrame:
    """A :class:`StrutFrame` (as it is) or the frame of a lattice structure."""
    if isinstance(structure, StrutFrame):
        if material is not None:
            raise ValueError("material: that of the struts of the frame (young, poisson)")
        return structure
    return strut_frame(structure, material, units=units, axis=axis)


def with_plates(frame: StrutFrame, axis=None) -> StrutFrame:
    """The frame with a rigid plate on each of its end faces along ``axis`` (by default
    that of its first level, or the longest): a master node at the centre of each face,
    the nodes of the face its slaves; the structure as a whole then ends at the two
    masters (:func:`column_conditions` holds and loads them)."""
    used = np.unique(frame.struts)
    masters_of = frame.masters()
    if axis is None:
        axis = frame.metadata.get("axis") or longest_axis(frame.nodes[used])
    start, end = end_faces(frame.nodes, used, axis)
    start = start[masters_of[start] < 0]
    end = end[masters_of[end] < 0]
    plates = np.vstack([frame.nodes[start].mean(axis=0), frame.nodes[end].mean(axis=0)])
    n = frame.n_nodes
    links = [*frame.links, (n, start), (n + 1, end)]
    levels = list(frame.levels)
    whole = Level.whole(frame.n_struts, [n], [n + 1], levels[0].name if levels else "structure")
    levels = [whole, *levels[1:]] if levels else [whole]
    meta = dict(frame.metadata, axis=axis, plates=[n, n + 1])
    return StrutFrame(
        np.vstack([frame.nodes, plates]),
        frame.struts,
        frame.radii,
        frame.young,
        frame.poisson,
        frame.density,
        frame.bores,
        links,
        levels,
        frame.cell,
        frame.base,
        meta,
        frame.flats,
        frame.across,
    )


def column_conditions(
    frame: StrutFrame, *, ends: str = "clamped", load: float = 1.0, axis=None
) -> list:
    """The conditions of a column along ``axis`` loaded by ``load`` (a compression,
    shared by the nodes of its top) between its two ends (the plates of
    :func:`with_plates` if it has them, else the ends of the structure as a whole, its
    first level, else its end faces): ``clamped`` (both ends held,
    the top free to move along the axis), ``pinned`` (the ends free to turn, the twist of
    the bottom held) or ``free`` (a cantilever: the bottom clamped, the top free)."""
    if ends not in ("clamped", "pinned", "free"):
        raise ValueError("ends: clamped, pinned or free")
    if axis is None:
        axis = frame.metadata.get("axis") or longest_axis(frame.nodes[np.unique(frame.struts)])
    e = _axis_vector(axis)
    k = int(np.argmax(np.abs(e)))
    if not np.isclose(abs(e[k]), 1.0):
        raise ValueError("column_conditions: an axis x, y or z")
    names = "xyz"
    others = [names[i] for i in range(3) if i != k]
    plates = frame.metadata.get("plates")
    if plates is not None:
        lo, hi = [int(plates[0])], [int(plates[1])]
    elif frame.levels and frame.metadata.get("axis") in (None, axis):
        lo, hi = frame.levels[0].ends[0]
    else:
        lo, hi = end_faces(frame.nodes, np.unique(frame.struts), axis)
    bottom, top = (
        NodeSelection(nodes=tuple(int(i) for i in lo)),
        NodeSelection(nodes=tuple(int(i) for i in hi)),
    )
    from morphogen.lattices.conditions import Load, components_of

    twist = "r" + names[k]
    rotations = "".join("r" + c for c in others)
    out = []
    if ends == "pinned":
        out.append(Load("fixed", bottom, components=components_of("xyz" + twist), name="bottom"))
        out.append(Load("fixed", top, components=components_of("".join(others)), name="top"))
    else:
        out.append(Load("fixed", bottom, components=components_of("all"), name="bottom"))
        if ends == "clamped":
            out.append(
                Load(
                    "fixed",
                    top,
                    components=components_of("".join(others) + rotations + twist),
                    name="top",
                )
            )
    out.append(
        Load("force", top, value=tuple(-float(load) * np.sign(e[k]) * np.eye(3)[k]), name="load")
    )
    return out


# -- the beams -------------------------------------------------------------------------------


def cowper_tube(poisson, ratio) -> np.ndarray:
    """Cowper's (1966) shear coefficient of a tube whose bore is ``ratio`` of its outer
    radius: ``6 (1 + ν)(1 + m²)² / ((7 + 6ν)(1 + m²)² + (20 + 12ν) m²)``, that of the disc
    at ``m = 0`` and ``2 (1 + ν) / (4 + 3ν)`` for a thin tube."""
    nu = np.asarray(poisson, dtype=float)
    m2 = np.asarray(ratio, dtype=float) ** 2
    return (
        6.0
        * (1.0 + nu)
        * (1.0 + m2) ** 2
        / ((7.0 + 6.0 * nu) * (1.0 + m2) ** 2 + (20.0 + 12.0 * nu) * m2)
    )


def torsion_constant(thickness, depth) -> np.ndarray:
    """The torsion constant ``J`` of rectangles of sides ``thickness`` and ``depth`` (Saint-Venant's
    series, Timoshenko & Goodier 1970): ``a b³ (1/3 - (64 b / π⁵ a) Σ tanh(n π a / 2 b) / n⁵)``,
    ``a`` the longer side, ``n`` odd; 0.1406 ``a⁴`` for a square."""
    t, w = np.broadcast_arrays(np.asarray(thickness, dtype=float), np.asarray(depth, dtype=float))
    a, b = np.maximum(t, w), np.minimum(t, w)
    n = np.arange(1, 40, 2).reshape((-1,) + (1,) * a.ndim)
    series = (np.tanh(n * np.pi * a / (2.0 * b)) / n**5).sum(axis=0)
    return a * b**3 * (1.0 / 3.0 - 64.0 * b / (np.pi**5 * a) * series)


def section_stiffness(radius, bore, young, poisson, shear="cowper", flats=None):
    """``EA``, ``EI``, ``GJ``, ``κGA`` (None for Euler–Bernoulli beams) and ``I_p / A`` of
    circular sections of outer ``radius`` and inner ``bore`` (0: solid). With ``flats`` (the
    thickness ``t`` and the depth ``w`` of rectangles, m x 2; rows of NaN: circular), ``EI``
    has two columns: about the axis of the thickness, ``E t w³ / 12``, and about that of the
    depth, ``E w t³ / 12`` (the soft one of a wall bent in its plane)."""
    r = np.asarray(radius, dtype=float)
    b = np.asarray(bore, dtype=float)
    e = np.asarray(young, dtype=float)
    nu = np.asarray(poisson, dtype=float)
    g = e / (2.0 * (1.0 + nu))
    area = np.pi * (r**2 - b**2)
    inertia = np.pi * (r**4 - b**4) / 4.0
    kappa = shear_coefficients(shear, nu)
    if kappa is not None and isinstance(shear, str):
        kappa = cowper_tube(nu, b / r)
    transverse = None if kappa is None else kappa * g * area
    ea, ei, gj, polar = e * area, e * inertia, g * 2.0 * inertia, 2.0 * inertia / area
    if flats is None:
        return ea, ei, gj, transverse, polar
    m = len(flats)
    ea, ei, gj, polar = (np.broadcast_to(v, (m,)).copy() for v in (ea, ei, gj, polar))
    ei = np.stack([ei, ei], axis=1)
    k = np.isfinite(flats[:, 0])
    t, w = flats[k].T
    e, g, nu = (np.broadcast_to(v, (m,))[k] for v in (e, g, nu))
    ea[k] = e * t * w
    ei[k] = np.stack([e * t * w**3, e * w * t**3], axis=1) / 12.0
    gj[k] = g * torsion_constant(t, w)
    polar[k] = (t**2 + w**2) / 12.0
    if transverse is not None:
        from morphogen.homogenization.frames import cowper_coefficient

        transverse = np.broadcast_to(transverse, (m,)).copy()
        kappa = cowper_coefficient(nu, "rectangular") if isinstance(shear, str) else float(shear)
        transverse[k] = kappa * g * t * w
    return ea, ei, gj, transverse, polar


def section_axes(vectors, across=None) -> tuple[np.ndarray, np.ndarray]:
    """The local axes of beams of ``vectors`` (m x 3 x 3, rows: along the beam, then the two
    axes of its section) and their lengths: those of
    :func:`~morphogen.lattices.analysis.local_axes`; for a flat strut, whose depth is along
    ``across`` (m x 3, NaN for the round ones), the axis of its thickness, then that of its
    depth."""
    axes, length = local_axes(vectors)
    if across is None:
        return axes, length
    k = np.isfinite(across[:, 0])
    along = axes[k, 0]
    depth = across[k] - np.einsum("ij,ij->i", across[k], along)[:, None] * along
    depth /= np.linalg.norm(depth, axis=1)[:, None]
    axes[k, 1], axes[k, 2] = np.cross(depth, along), depth
    return axes, length


def beam_matrices(
    vectors, axial, bending, torsion, shear=None, force=None, polar=None, across=None
):
    """The elastic and geometric stiffness (m x 12 x 12, global axes, dofs ``u v w θx θy
    θz`` of each end) of 3D Timoshenko beams (``shear`` = ``κGA``; None: Euler–Bernoulli)
    of ``vectors``, ``EA``, ``EI`` (both axes; or two columns, about the thickness and about
    the depth of flat struts whose depth is along ``across``, :func:`section_stiffness`),
    ``GJ``, under the axial forces ``force`` (positive in tension) with ``polar`` =
    ``I_p / A``: those of :func:`morphogen.homogenization.frames.space_beam_matrices`,
    vectorized."""
    d = np.asarray(vectors, dtype=float).reshape(-1, 3)
    m = len(d)
    axes, length = section_axes(d, across)
    L = length
    bending = np.asarray(bending, dtype=float)
    # the deflections along the two axes of the section: each bends the beam about the other
    bendings = (bending[:, 1], bending[:, 0]) if bending.ndim == 2 else (bending, bending)
    phis = [
        np.zeros(m) if shear is None else 12.0 * b / (np.asarray(shear, dtype=float) * L**2)
        for b in bendings
    ]
    ke = np.zeros((m, 12, 12))
    a, t = axial / L, torsion / L
    for i, j, v in ((0, 6, a), (3, 9, t)):
        ke[:, i, i] = ke[:, j, j] = v
        ke[:, i, j] = ke[:, j, i] = -v
    flip = np.array([1.0, -1.0, 1.0, -1.0])
    planes = ((np.array([1, 5, 7, 11]), np.ones(4)), (np.array([2, 4, 8, 10]), flip))
    for (dofs, sign), bend, phi in zip(planes, bendings, phis, strict=True):
        b = bend / L**3 / (1.0 + phi)
        plane = np.zeros((m, 4, 4))
        plane[:, 0, 0] = plane[:, 2, 2] = 12.0
        plane[:, 0, 2] = plane[:, 2, 0] = -12.0
        for i, j, s in ((0, 1, 1.0), (0, 3, 1.0), (1, 2, -1.0), (2, 3, -1.0)):
            plane[:, i, j] = plane[:, j, i] = s * 6.0 * L
        plane[:, 1, 1] = plane[:, 3, 3] = (4.0 + phi) * L**2
        plane[:, 1, 3] = plane[:, 3, 1] = (2.0 - phi) * L**2
        plane *= b[:, None, None]
        ke[:, dofs[:, None], dofs[None, :]] += plane * sign[:, None] * sign[None, :]
    kg = None
    if force is not None:
        n = np.asarray(force, dtype=float)
        kg = np.zeros((m, 12, 12))
        for (dofs, sign), phi in zip(planes, phis, strict=True):
            g = n / (30.0 * L * (1.0 + phi) ** 2)
            p = 36.0 + 60.0 * phi + 30.0 * phi**2
            q = (4.0 + 5.0 * phi + 2.5 * phi**2) * L**2
            r = -(1.0 + 5.0 * phi + 2.5 * phi**2) * L**2
            geo = np.zeros((m, 4, 4))
            geo[:, 0, 0] = geo[:, 2, 2] = p
            geo[:, 0, 2] = geo[:, 2, 0] = -p
            for i, j, s in ((0, 1, 1.0), (0, 3, 1.0), (1, 2, -1.0), (2, 3, -1.0)):
                geo[:, i, j] = geo[:, j, i] = s * 3.0 * L
            geo[:, 1, 1] = geo[:, 3, 3] = q
            geo[:, 1, 3] = geo[:, 3, 1] = r
            geo *= g[:, None, None]
            kg[:, dofs[:, None], dofs[None, :]] += geo * sign[:, None] * sign[None, :]
        tw = n * (np.zeros(m) if polar is None else np.asarray(polar, dtype=float)) / L
        kg[:, 3, 3] = kg[:, 9, 9] = tw
        kg[:, 3, 9] = kg[:, 9, 3] = -tw

    def rotate(k):
        k5 = k.reshape(m, 4, 3, 4, 3)
        return np.einsum("mki,makbl,mlj->maibj", axes, k5, axes).reshape(m, 12, 12)

    return rotate(ke), (None if kg is None else rotate(kg))


# -- the model ---------------------------------------------------------------------------------


@dataclass
class BeamMesh:
    """The beams of a frame: its ``nodes`` (those of the frame first, then the inner nodes
    of the struts), the ``elements`` (node pairs), the ``strut`` of each, their sections
    (``radius``, ``bore``), materials, and the ``chain`` of the nodes of each strut
    (``chain_nodes[chain_start[s]:chain_start[s + 1]]``, from its first node to its
    second); of flat struts, the thickness and the depth of their beams (``flats``, NaN for
    the round ones) and the direction of their depth (``across``)."""

    nodes: np.ndarray
    elements: np.ndarray
    strut: np.ndarray
    radius: np.ndarray
    bore: np.ndarray
    young: np.ndarray
    poisson: np.ndarray
    density: np.ndarray
    chain_nodes: np.ndarray
    chain_start: np.ndarray
    joints: object = None
    flats: np.ndarray | None = None
    across: np.ndarray | None = None

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    def sections(self, shear="cowper"):
        """The stiffnesses of the sections of the beams (:func:`section_stiffness`)."""
        return section_stiffness(
            self.radius, self.bore, self.young, self.poisson, shear, self.flats
        )

    def chain(self, strut: int) -> np.ndarray:
        return self.chain_nodes[self.chain_start[strut] : self.chain_start[strut + 1]]

    def vectors(self) -> np.ndarray:
        return self.nodes[self.elements[:, 1]] - self.nodes[self.elements[:, 0]]


def mesh_frame(
    frame: StrutFrame,
    elements: int = 4,
    *,
    joints: str = "penalized",
    rule="angle",
    factor: float = PENALTY_FACTOR,
    fraction: float = END_FRACTION,
) -> BeamMesh:
    """Each strut of a frame cut into ``elements`` beams, after its stiffened ends at its
    joints (``joints``, ``rule``, ``factor``, ``fraction``: as
    :func:`~morphogen.lattices.joints.joint_lengths`; a beam each, its section enlarged, both
    sides of a flat one)."""
    if joints not in JOINTS:
        raise ValueError(f"joints: one of {', '.join(JOINTS)}, got {joints!r}")
    k = int(elements)
    if k < 1:
        raise ValueError("elements: at least one beam per strut")
    nodes, struts = frame.nodes, frame.struts
    m = len(struts)
    vec = nodes[struts[:, 1]] - nodes[struts[:, 0]]
    length = np.linalg.norm(vec, axis=1)
    if np.any(length <= 0):
        raise ValueError("a strut of zero length")
    joint = None
    ends = np.zeros((m, 2))
    if joints != "none":
        joint = joint_lengths(
            nodes, struts, frame.radii, kind=joints, rule=rule, factor=factor, fraction=fraction
        )
        ends = joint.lengths
    bores = np.zeros(m) if frame.bores is None else frame.bores
    stiff = factor if joints == "penalized" else RIGID_FACTOR
    has = ends > 0
    count = k + has.sum(axis=1)
    chain_start = np.concatenate([[0], np.cumsum(count + 1)])
    chain_nodes = np.empty(int(chain_start[-1]), dtype=np.int64)
    new_points, elem, elem_strut, elem_radius, elem_bore = [], [], [], [], []
    next_node = len(nodes)
    for h1 in (False, True):
        for h2 in (False, True):
            idx = np.flatnonzero((has[:, 0] == h1) & (has[:, 1] == h2))
            if not len(idx):
                continue
            n_seg = k + int(h1) + int(h2)
            start = ends[idx, 0] / length[idx]
            stop = 1.0 - ends[idx, 1] / length[idx]
            t = start[:, None] + (stop - start)[:, None] * np.linspace(0.0, 1.0, k + 1)[None, :]
            if h1:
                t = np.hstack([np.zeros((len(idx), 1)), t])
            if h2:
                t = np.hstack([t, np.ones((len(idx), 1))])
            inner = t[:, 1:-1]
            pts = nodes[struts[idx, 0]][:, None, :] + inner[:, :, None] * vec[idx][:, None, :]
            ids = next_node + np.arange(inner.size).reshape(inner.shape)
            next_node += inner.size
            new_points.append(pts.reshape(-1, 3))
            chain = np.hstack([struts[idx, :1], ids, struts[idx, 1:]])
            chain_nodes[chain_start[idx][:, None] + np.arange(n_seg + 1)] = chain
            elem.append(np.stack([chain[:, :-1], chain[:, 1:]], axis=2).reshape(-1, 2))
            elem_strut.append(np.repeat(idx, n_seg))
            r = np.repeat(frame.radii[idx][:, None], n_seg, axis=1)
            bo = np.repeat(bores[idx][:, None], n_seg, axis=1)
            if h1:
                r[:, 0], bo[:, 0] = stiff * frame.radii[idx], 0.0
            if h2:
                r[:, -1], bo[:, -1] = stiff * frame.radii[idx], 0.0
            elem_radius.append(r.ravel())
            elem_bore.append(bo.ravel())
    all_nodes = np.vstack([nodes, *new_points]) if new_points else nodes.copy()
    strut_of = np.concatenate(elem_strut) if elem_strut else np.zeros(0, dtype=np.int64)
    radius = np.concatenate(elem_radius) if elem_radius else np.zeros(0)
    flats = across = None
    if frame.flats is not None:
        flats = frame.flats[strut_of] * (radius / frame.radii[strut_of])[:, None]
        across = frame.across[strut_of]
    return BeamMesh(
        all_nodes,
        np.vstack(elem) if elem else np.zeros((0, 2), dtype=np.int64),
        strut_of,
        radius,
        np.concatenate(elem_bore) if elem_bore else np.zeros(0),
        frame.young[strut_of],
        frame.poisson[strut_of],
        frame.density[strut_of],
        chain_nodes,
        chain_start,
        joint,
        flats,
        across,
    )


def _select(where, base, n_nodes: int) -> np.ndarray:
    """The nodes a selection names: its indices as they are when it gives them alone (the
    rigid nodes included), else those it selects in ``base``."""
    only_nodes = where.nodes is not None and all(
        getattr(where, key) is None for key in ("plane", "box", "sphere", "point", "cells")
    )
    if only_nodes:
        idx = np.asarray(where.nodes, dtype=np.int64)
        if np.any((idx < 0) | (idx >= n_nodes)):
            raise ValueError(f"selection.nodes: indices from 0 to {n_nodes - 1}")
        return idx
    return where.select(base)


class BucklingModel:
    """The beams of a frame (:func:`mesh_frame`) with its rigid nodes eliminated, their
    elastic stiffness, the static analysis of conditions and the geometric stiffness of
    its axial forces (see the module)."""

    def __init__(
        self,
        frame: StrutFrame,
        elements: int = 4,
        *,
        shear="cowper",
        joints: str = "penalized",
        rule="angle",
        factor: float = PENALTY_FACTOR,
        fraction: float = END_FRACTION,
    ):
        self.frame = frame
        self.mesh = mesh_frame(
            frame, elements, joints=joints, rule=rule, factor=factor, fraction=fraction
        )
        self.shear = shear
        mesh = self.mesh
        ea, ei, gj, kga, polar = mesh.sections(shear)
        self.EA, self.EI, self.GJ, self.kGA, self.polar = ea, ei, gj, kga, polar
        self.lengths = np.linalg.norm(mesh.vectors(), axis=1)
        self.ke, _ = beam_matrices(mesh.vectors(), ea, ei, gj, kga, across=mesh.across)
        n = mesh.n_nodes
        self.dofs = (6 * mesh.elements[:, :, None] + np.arange(6)).reshape(-1, 12)
        self._rows = np.repeat(self.dofs, 12, axis=1).ravel()
        self._cols = np.tile(self.dofs, (1, 12)).ravel()
        # the rigid nodes: the master of each node (the frame's; the inner nodes free)
        masters = np.full(n, -1, dtype=np.int64)
        masters[: frame.n_nodes] = frame.masters()
        active = np.zeros(n, dtype=bool)
        active[mesh.elements.ravel()] = True
        active[masters[masters >= 0]] = True
        independent = active & (masters < 0)
        self.masters = masters
        self.independent = independent
        index = np.full(n, -1, dtype=np.int64)
        index[independent] = np.arange(int(independent.sum()))
        self.index = index
        self.transform = self._transform()

    @property
    def n_reduced(self) -> int:
        return 6 * int(self.independent.sum())

    def _transform(self) -> sp.csr_matrix:
        """``T`` (6n x 6n'): the dofs of the nodes from those of the independent nodes."""
        n = self.mesh.n_nodes
        rows, cols, vals = [], [], []
        free = np.flatnonzero(self.independent)
        for c in range(6):
            rows.append(6 * free + c)
            cols.append(6 * self.index[free] + c)
            vals.append(np.ones(len(free)))
        slaves = np.flatnonzero(self.masters >= 0)
        if len(slaves):
            if np.any(~self.independent[self.masters[slaves]]):
                raise ValueError("links: a master with no struts nor slaves of its own")
            p = self.masters[slaves]
            q = self.index[p]
            r = self.mesh.nodes[slaves] - self.mesh.nodes[p]
            for c in range(6):  # u_s = u_p + θ_p × r, θ_s = θ_p
                rows.append(6 * slaves + c)
                cols.append(6 * q + c)
                vals.append(np.ones(len(slaves)))
            for row, col, value in (
                (0, 4, r[:, 2]),
                (0, 5, -r[:, 1]),
                (1, 5, r[:, 0]),
                (1, 3, -r[:, 2]),
                (2, 3, r[:, 1]),
                (2, 4, -r[:, 0]),
            ):
                rows.append(6 * slaves + row)
                cols.append(6 * q + col)
                vals.append(value)
        return sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(6 * n, self.n_reduced),
        )

    def assemble(self, blocks) -> sp.csr_matrix:
        """The reduced matrix ``Tᵀ K T`` of element blocks (m x 12 x 12)."""
        n = 6 * self.mesh.n_nodes
        k = sp.csr_matrix((np.asarray(blocks).ravel(), (self._rows, self._cols)), shape=(n, n))
        t = self.transform
        return (t.T @ k @ t).tocsr()

    def masses(self) -> np.ndarray:
        """The mass of each beam, of the section of its strut: the stiffened ends, whose beams
        are wider, weigh as the rest."""
        return self.mesh.density * self.frame.areas()[self.mesh.strut] * self.lengths

    def loads(self, conditions) -> tuple[np.ndarray, dict]:
        """The applied loads (6n, all nodes) and the prescribed dofs (reduced) and values."""
        frame, mesh = self.frame, self.mesh
        base = frame.base if frame.base is not None else frame
        f = np.zeros(6 * mesh.n_nodes)
        values: dict[int, float] = {}
        for load in loads_of(conditions):
            if load.kind == "gravity":
                g = np.asarray(load.value, dtype=float)
                weight = self.masses()[:, None] * g[None, :]
                for end in (0, 1):
                    np.add.at(f, (6 * mesh.elements[:, end])[:, None] + np.arange(3), 0.5 * weight)
                continue
            nodes = _select(load.where, base, frame.n_nodes)
            if not len(nodes):
                raise ValueError(f"{load.label}: selects no node ({load.where.describe()})")
            if np.any(self.masters[nodes] >= 0):
                raise ValueError(
                    f"{load.label}: on nodes that move with a rigid node (its master instead)"
                )
            if np.any(~self.independent[nodes]):
                raise ValueError(f"{load.label}: on nodes that hold no strut")
            if load.kind in ("fixed", "displacement"):
                for c, v in load.prescribed().items():
                    for d in 6 * self.index[nodes] + c:
                        values[int(d)] = float(v)
                continue
            share = 1.0 if load.per_node else 1.0 / len(nodes)
            offset = 0 if load.kind == "force" else 3
            vec = np.asarray(load.value, dtype=float) * share
            np.add.at(
                f,
                (6 * nodes)[:, None] + offset + np.arange(3),
                np.broadcast_to(vec, (len(nodes), 3)),
            )
        if not values:
            raise ValueError("conditions: at least one fixed or prescribed displacement")
        return f, values

    def static(self, conditions):
        """The displacements (n x 6) of the linear static analysis of ``conditions``, the
        axial force of each beam and the free reduced dofs."""
        f, values = self.loads(conditions)
        k = self.assemble(self.ke)
        t = self.transform
        fr = t.T @ f
        nr = self.n_reduced
        prescribed = np.zeros(nr, dtype=bool)
        idx = np.fromiter(values, dtype=np.int64, count=len(values))
        prescribed[idx] = True
        ubar = np.zeros(nr)
        ubar[idx] = [values[d] for d in idx]
        free = np.flatnonzero(~prescribed)
        kff = k[free][:, free].tocsc()
        rhs = fr[free] - k[free] @ ubar
        lu = factorize(kff)
        q = lu.solve(rhs)
        if not np.all(np.isfinite(q)):
            raise ValueError(
                "the frame is a mechanism under these conditions: hold more components"
            )
        ur = ubar.copy()
        ur[free] = q
        u = (t @ ur).reshape(-1, 6)
        return u, self.axial_forces(u), free, lu

    def axial_forces(self, u) -> np.ndarray:
        """The axial force of each beam (positive in tension) of displacements ``u``."""
        u = np.asarray(u, dtype=float).reshape(-1, 6)
        e = self.mesh.elements
        d = self.mesh.vectors() / self.lengths[:, None]
        stretch = np.einsum("ij,ij->i", u[e[:, 1], :3] - u[e[:, 0], :3], d)
        return self.EA / self.lengths * stretch

    def geometric(self, forces) -> np.ndarray:
        """The geometric stiffness of the beams under their axial ``forces`` (m x 12 x 12)."""
        _, kg = beam_matrices(
            self.mesh.vectors(),
            self.EA,
            self.EI,
            self.GJ,
            self.kGA,
            forces,
            self.polar,
            self.mesh.across,
        )
        return kg

    def expand(self, q, free) -> np.ndarray:
        """The displacements (n x 6) of the free reduced dofs ``q``."""
        ur = np.zeros(self.n_reduced)
        ur[free] = q
        return (self.transform @ ur).reshape(-1, 6)


def factorize(matrix):
    """The sparse LU factors of a symmetric positive definite stiffness: the minimum degree
    ordering of ``A + Aᵀ`` and the pivots on the diagonal, which keep that ordering (the
    partial pivoting of SuperLU, which the rotations of the nodes drive off the diagonal,
    multiplied the fill by 100 on these frames, and the ordering of ``AᵀA`` by 3 to 5); with
    partial pivoting again should a pivot vanish, and a ``ValueError`` for a mechanism."""
    try:
        return spd_lu(matrix)
    except RuntimeError as exc:
        raise ValueError(
            "the frame is a mechanism under these conditions: hold more components"
        ) from exc


def _eigen(ke, kg, modes: int, lu=None, tol: float = 1e-10):
    """The lowest positive factors ``λ`` of ``(K_e + λ K_g) φ = 0`` and their vectors:
    densely, the largest ``μ = 1/λ`` of ``−K_g φ = μ K_e φ``; else that largest ``μ``
    roughly (Lanczos on ``K_e⁻¹ K_g``), then the factors next to ``σ =`` :data:`SHIFT`
    ``/ μ`` by the shift and invert of the buckling mode of ARPACK, ``(K_e + σ K_g)⁻¹
    K_e`` (Grimes, Lewis & Simon 1994), the clusters of the modes of the struts of a
    lattice resolved. Both start from the same vector of a seeded generator, so that a
    frame gives the same modes from one run to the next (in a cluster, the same
    combination of them)."""
    n = ke.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((0, 0))
    if n <= DENSE_LIMIT:
        from morphogen.homogenization.frames import _buckling

        return _buckling(ke.toarray(), kg.toarray(), np.eye(n), modes)
    k = min(int(modes), n - 2)
    lu = factorize(ke) if lu is None else lu
    minv = spla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
    start = np.random.default_rng(0).standard_normal(n)
    # the Ritz value of the largest μ is below it: 1 / it is above the least factor
    first = spla.eigsh(
        -kg,
        k=1,
        M=ke,
        Minv=minv,
        which="LA",
        ncv=min(n, 20),
        tol=1e-2,
        v0=start,
        return_eigenvectors=False,
        maxiter=100 * n,
    )
    top = float(np.max(first))
    if not top > 0:
        return np.zeros(0), np.zeros((n, 0))
    sigma = SHIFT / top
    ncv = min(n, max(2 * k + 1, 30))
    for _ in range(3):
        shifted = factorize(ke + sigma * kg)
        opinv = spla.LinearOperator((n, n), matvec=shifted.solve, dtype=float)
        lam, phi = spla.eigsh(
            ke,
            k=k,
            M=-kg,
            sigma=sigma,
            which="LM",
            mode="buckling",
            ncv=ncv,
            OPinv=opinv,
            tol=tol,
            v0=start,
            maxiter=100 * n,
        )
        keep = lam > 0
        lam, phi = lam[keep], phi[:, keep]
        if not len(lam) or lam.min() >= sigma:
            break
        sigma = SHIFT * float(lam.min())  # factors below the shift: shift below them
    order = np.argsort(lam)
    return lam[order], phi[:, order]


# -- the levels of the modes -----------------------------------------------------------------


def _strut_level(frame: StrutFrame) -> Level:
    """The struts as the last level (each its own member, between its two nodes)."""
    m = frame.n_struts
    level = Level.__new__(Level)
    level.name = "struts"
    level.member = np.arange(m)
    level.ends = list(zip(frame.struts[:, :1], frame.struts[:, 1:], strict=True))
    return level


def _incidence(mesh: BeamMesh, member: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pairs (member, node) of the nodes of the members of a level (each once)."""
    s = np.flatnonzero(member >= 0)
    if not len(s):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    counts = mesh.chain_start[s + 1] - mesh.chain_start[s]
    start = np.repeat(mesh.chain_start[s], counts)
    offset = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    nodes = mesh.chain_nodes[start + offset]
    members = np.repeat(member[s], counts)
    key = np.unique(members * (mesh.n_nodes + 1) + nodes)
    return key // (mesh.n_nodes + 1), key % (mesh.n_nodes + 1)


def _owners(level: Level, finer: Level) -> np.ndarray:
    """The member of ``level`` that holds each member of the ``finer`` level (-1: none)."""
    out = np.full(finer.n_members, -1, dtype=np.int64)
    s = np.flatnonzero((finer.member >= 0) & (level.member >= 0))
    out[finer.member[s]] = level.member[s]
    return out


def _skeleton(
    level: Level, finer: Level, finer_ends: _Ends, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs (member, node) of the nodes where the members of ``level`` are measured:
    the nodes of the ends of the members of the ``finer`` level they hold (so that the
    bowing of those members between their ends is theirs, not that of ``level``)."""
    owner = _owners(level, finer)
    members, nodes = [], []
    for finer_members, idx, _ in finer_ends.pairs:
        o = owner[finer_members]
        keep = o >= 0
        members.append(o[keep])
        nodes.append(idx[keep])
    if not members:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    key = np.unique(np.concatenate(members) * (n_nodes + 1) + np.concatenate(nodes))
    return key // (n_nodes + 1), key % (n_nodes + 1)


@dataclass
class _Ends:
    """The geometry of the members of a level: the centres of their ends, their axes and
    lengths, and the incidences of the nodes of their ends."""

    start: np.ndarray
    end: np.ndarray
    axis: np.ndarray
    length: np.ndarray
    pairs: tuple


def _ends_of(level: Level, nodes: np.ndarray) -> _Ends:
    count = level.n_members
    pairs = []
    centres = []
    for side in (0, 1):
        sets = [e[side] for e in level.ends]
        sizes = np.array([len(s) for s in sets], dtype=np.int64)
        members = np.repeat(np.arange(count), sizes)
        idx = np.concatenate(sets) if count else np.zeros(0, dtype=np.int64)
        c = np.zeros((count, 3))
        for a in range(3):
            c[:, a] = np.bincount(members, weights=nodes[idx, a], minlength=count) / np.maximum(
                sizes, 1
            )
        pairs.append((members, idx, sizes))
        centres.append(c)
    vec = centres[1] - centres[0]
    length = np.linalg.norm(vec, axis=1)
    if np.any(length <= 0):
        raise ValueError(f"level {level.name!r}: a member whose two ends coincide")
    return _Ends(centres[0], centres[1], vec / length[:, None], length, tuple(pairs))


def _end_motion(u, nodes, centre, axis, length, pairs, count):
    """The mean translation of the nodes of each end and its twist about the axis of its
    member (the rotation of the nodes about it for a face, their rotations about it for a
    node or nodes on the axis)."""
    members, idx, sizes = pairs
    t = np.zeros((count, 3))
    for a in range(3):
        t[:, a] = np.bincount(members, weights=u[idx, a], minlength=count) / np.maximum(sizes, 1)
    e = axis[members]
    r = nodes[idx] - centre[members]
    r_perp = r - np.einsum("ij,ij->i", r, e)[:, None] * e
    moment = np.einsum("ij,ij->i", np.cross(r_perp, u[idx, :3] - t[members]), e)
    inertia = np.einsum("ij,ij->i", r_perp, r_perp)
    num = np.bincount(members, weights=moment, minlength=count)
    den = np.bincount(members, weights=inertia, minlength=count)
    spin = np.bincount(members, weights=np.einsum("ij,ij->i", u[idx, 3:], e), minlength=count)
    spin = spin / np.maximum(sizes, 1)
    small = den <= 1e-9 * np.maximum(sizes, 1) * length**2
    twist = np.where(small, spin, num / np.where(small, 1.0, den))
    return t, twist


def member_scores(
    mesh: BeamMesh, u, level: Level, ends: _Ends | None = None, incidence=None
) -> np.ndarray:
    """The score ``ψ = max |d| / L`` of each member of a level in the displacements ``u``
    (n x 6): ``d`` the deviation of its nodes from the motion of the straight member that
    follows its ends (see the module)."""
    nodes = mesh.nodes
    u = np.asarray(u, dtype=float).reshape(-1, 6)
    ends = _ends_of(level, nodes) if ends is None else ends
    count = level.n_members
    members, idx = _incidence(mesh, level.member) if incidence is None else incidence
    ta, wa = _end_motion(u, nodes, ends.start, ends.axis, ends.length, ends.pairs[0], count)
    tb, wb = _end_motion(u, nodes, ends.end, ends.axis, ends.length, ends.pairs[1], count)
    e = ends.axis[members]
    L = ends.length[members]
    rel = nodes[idx] - ends.start[members]
    s = np.clip(np.einsum("ij,ij->i", rel, e) / L, 0.0, 1.0)
    r = rel - (s * L)[:, None] * e
    chord = (tb - ta)[members]
    spin = (
        np.cross(e, chord) / L[:, None] + ((1.0 - s) * wa[members] + s * wb[members])[:, None] * e
    )
    c = (1.0 - s)[:, None] * ta[members] + s[:, None] * tb[members] + np.cross(spin, r)
    dev = np.linalg.norm(u[idx, :3] - c, axis=1)
    out = np.zeros(count)
    np.maximum.at(out, members, dev / L)
    return out


@dataclass
class ModeReport:
    """The level and the place of a mode: its ``index`` and ``factor``, the ``level`` that
    governs it (an index of :attr:`BucklingResult.levels`, 0 the structure) and its
    ``name``, the ``scores`` ``ψ_ℓ`` and the ``shares`` ``ψ_ℓ² / Σ ψ²`` of the levels,
    ``where`` it lies (:data:`PLACES`: ``global``; a local mode near the ``ends`` of the
    structure, at its lateral ``faces``, at both (``edges``: the rims of its end faces),
    ``throughout`` it or ``inside`` it), the level it is ``coupled`` with (-1: none; a
    share of at least :data:`INTERACTION`) and its ``coupled_name``, the ``multiplicity``
    of its cluster (the modes within :data:`CLUSTER` of its factor; ``open_cluster`` when
    the last mode computed is one of them: there may be more), whose places are read
    together, the weights of the members of the governing level within the boundary
    layers of the ends (``end_share``; ``end_fraction`` the share of those members), of
    the lateral faces (``face_share``, ``face_fraction``) and of both
    (``edge_share``, ``edge_fraction``), whether it lies ``in_core`` (at most half the
    share of the members near the lateral faces), the share of the bottom end in that of the ends
    (``bottom_share``), the ``participation`` ratio, the ``span`` along the axis (0 at the
    bottom, 1 at the top) that holds :data:`SPAN` of the weight and the ``members`` that
    bow the most (indices in their level, the first the most)."""

    index: int
    factor: float
    level: int
    name: str
    scores: np.ndarray
    shares: np.ndarray
    where: str
    coupled: int = -1
    coupled_name: str = ""
    multiplicity: int = 1
    open_cluster: bool = False
    end_share: float = 0.0
    end_fraction: float = 0.0
    face_share: float = 0.0
    face_fraction: float = 0.0
    edge_share: float = 0.0
    edge_fraction: float = 0.0
    in_core: bool = False
    bottom_share: float = 0.5
    participation: float = 1.0
    span: tuple = (0.0, 1.0)
    members: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def is_global(self) -> bool:
        return self.level == 0

    def _span(self) -> str:
        return f"{self.span[0]:.2f} to {self.span[1]:.2f} of its length"

    def describe(self) -> str:
        """A sentence: the factor, the level and the place of the mode."""
        side = (
            "near its bottom end"
            if self.bottom_share >= 0.8
            else "near its top end"
            if self.bottom_share <= 0.2
            else "near both its ends"
        )
        if self.is_global:
            place = "global buckling of the structure"
            if self.coupled >= 0:
                place += f", coupled with local buckling of the {self.coupled_name}"
            if self.where == "ends":
                place += f", localized {side}"
            elif self.where == "inside":
                place += f", localized inside it ({self._span()})"
        else:
            place = f"local buckling of the {self.name}"
            if self.where == "ends":
                place += f", localized {side}"
            elif self.where == "edges":
                place += f", localized {side}, at its lateral faces (the rims of its end faces)"
            elif self.where == "faces":
                place += ", localized at its lateral faces"
            elif self.where == "inside":
                place += f", localized inside it ({self._span()})"
            else:
                place += ", throughout the structure"
            if self.in_core and self.where in ("ends", "inside", "throughout"):
                place += ", in its core (away from its lateral faces)"
            if self.coupled == 0:
                place += ", coupled with global buckling"
            elif self.coupled > 0:
                place += f", coupled with local buckling of the {self.coupled_name}"
        shares = f"share {self.shares[self.level]:.2f}"
        if self.coupled >= 0:
            shares += f" and {self.shares[self.coupled]:.2f}"
        if self.multiplicity > 1:
            least = "at least " if self.open_cluster else ""
            shares += f"; {least}{self.multiplicity} modes within {100 * CLUSTER:g} %"
        return f"mode {self.index + 1}: factor {self.factor:.6g}, {place} ({shares})"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "factor": float(self.factor),
            "level": int(self.level),
            "name": self.name,
            "scores": [float(v) for v in self.scores],
            "shares": [float(v) for v in self.shares],
            "where": self.where,
            "coupled": int(self.coupled),
            "coupled_name": self.coupled_name,
            "multiplicity": int(self.multiplicity),
            "open_cluster": bool(self.open_cluster),
            "end_share": float(self.end_share),
            "end_fraction": float(self.end_fraction),
            "face_share": float(self.face_share),
            "face_fraction": float(self.face_fraction),
            "edge_share": float(self.edge_share),
            "edge_fraction": float(self.edge_fraction),
            "in_core": bool(self.in_core),
            "bottom_share": float(self.bottom_share),
            "participation": float(self.participation),
            "span": [float(self.span[0]), float(self.span[1])],
            "members": [int(v) for v in self.members[:5]],
        }


def _lateral_depth(points, at, base, axis) -> np.ndarray:
    """The depth of the points ``at`` below the lateral surface of the structure of the
    nodes ``points`` along ``axis`` (through ``base``): their distance to the boundary of
    the convex hull of the cross-section (the projection of ``points`` across ``axis``), or
    to the sides of the band of a planar structure."""
    helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
    f1 = np.cross(axis, helper)
    f1 /= np.linalg.norm(f1)
    f2 = np.cross(axis, f1)
    frame = np.stack([f1, f2], axis=1)
    across = (np.asarray(points) - base) @ frame
    c = (np.asarray(at) - base) @ frame
    lo, hi = across.min(axis=0), across.max(axis=0)
    extent = hi - lo
    if np.all(extent > 1e-9 * max(float(extent.max()), 1e-300)):
        try:
            from scipy.spatial import ConvexHull

            eq = ConvexHull(across).equations
            return np.maximum(np.min(-(c @ eq[:, :2].T + eq[:, 2]), axis=1), 0.0)
        except Exception:  # pragma: no cover - a degenerate hull: the box below
            pass
    keep = extent > 1e-9 * max(float(extent.max()), 1e-300)
    if not keep.any():
        return np.full(len(c), np.inf)
    return np.min(np.hstack([c - lo, hi - c])[:, np.concatenate([keep, keep])], axis=1)


def _weighted_span(z, w, part: float = SPAN) -> tuple[float, float]:
    """The interval of the positions ``z`` between the quantiles ``(1 − part)/2`` and ``(1 +
    part)/2`` of the weights ``w``."""
    order = np.argsort(z)
    z, w = z[order], w[order]
    total = float(w.sum())
    if not total > 0:
        return 0.0, 1.0
    c = np.cumsum(w) / total
    lo = float(z[min(np.searchsorted(c, 0.5 * (1.0 - part)), len(z) - 1)])
    hi = float(z[min(np.searchsorted(c, 0.5 * (1.0 + part)), len(z) - 1)])
    return lo, hi


# -- the results -------------------------------------------------------------------------------


@dataclass
class BucklingResult:
    """The linear buckling of a frame: its ``model`` (:class:`BucklingModel`), the critical
    ``factors`` of the loads (ascending) and their ``modes`` (k x n x 6, the nodes of the
    beams, normalized to a largest translation of 1), the displacements ``u0`` (n x 6) and
    the axial ``forces`` (per beam) of the loads, the ``levels`` of the members (the
    structure first, the struts last), the ``conditions`` and ``info``."""

    model: BucklingModel
    factors: np.ndarray
    modes: np.ndarray
    u0: np.ndarray
    forces: np.ndarray
    levels: list
    conditions: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def frame(self) -> StrutFrame:
        return self.model.frame

    @property
    def mesh(self) -> BeamMesh:
        return self.model.mesh

    @property
    def critical(self) -> float:
        """The least factor (inf when no compression buckles the frame)."""
        return float(self.factors[0]) if len(self.factors) else math.inf

    def strut_forces(self) -> np.ndarray:
        """The axial force of each strut (that of its beams)."""
        out = np.zeros(self.frame.n_struts)
        out[self.mesh.strut] = self.forces
        return out

    def reaction(self, nodes) -> np.ndarray:
        """The force (three components) that the beams take from ``nodes`` under the loads, its
        sum over them: at the nodes driven by a prescribed displacement, the load there, which
        :attr:`critical` times gives the buckling load."""
        e = self.mesh.elements
        ends = np.hstack([self.u0[e[:, 0]], self.u0[e[:, 1]]])
        forces = np.einsum("mij,mj->mi", self.model.ke, ends).reshape(-1, 2, 6)[:, :, :3]
        return forces[np.isin(e, np.asarray(nodes, dtype=np.int64))].sum(axis=0)

    def _geometry(self):
        """The ends of the members of each level and the nodes where they are measured
        (those of the ends of the members of the next level; all theirs for the struts)."""
        if not hasattr(self, "_cache"):
            mesh = self.mesh
            ends = [_ends_of(level, mesh.nodes) for level in self.levels]
            out = []
            for i, level in enumerate(self.levels):
                if i + 1 < len(self.levels):
                    inc = _skeleton(level, self.levels[i + 1], ends[i + 1], mesh.n_nodes)
                else:
                    inc = _incidence(mesh, level.member)
                out.append((ends[i], inc))
            self._cache = out
        return self._cache

    def scores(self, k: int, level: int | None = None):
        """The scores ``ψ`` of the members of each level in mode ``k`` (of one ``level``
        alone when given)."""
        mode = self.modes[k]
        geometry = self._geometry()
        if level is not None:
            ends, inc = geometry[level]
            return member_scores(self.mesh, mode, self.levels[level], ends, inc)
        return [
            member_scores(self.mesh, mode, lev, ends, inc)
            for lev, (ends, inc) in zip(self.levels, geometry, strict=True)
        ]

    def cluster(self, k: int) -> np.ndarray:
        """The modes whose factors are within :data:`CLUSTER` of that of mode ``k``."""
        f = np.asarray(self.factors, dtype=float)
        return np.flatnonzero(np.abs(f / f[int(k)] - 1.0) <= CLUSTER)

    def report(self, k: int = 0) -> ModeReport:
        """The level that governs mode ``k`` and where it lies (:class:`ModeReport`)."""
        k = int(k)
        if not 0 <= k < len(self.factors):
            raise IndexError(f"mode {k}: there are {len(self.factors)} modes")
        per_member = self.scores(k)
        scores = np.array([float(s.max()) if len(s) else 0.0 for s in per_member])
        total = float(np.sum(scores**2))
        shares = scores**2 / total if total > 0 else np.zeros_like(scores)
        level = int(np.argmax(scores))
        name = self.levels[level].name
        group = self.cluster(k)
        out = ModeReport(k, float(self.factors[k]), level, name, scores, shares, "throughout")
        out.multiplicity = len(group)
        out.open_cluster = bool(len(self.factors) > 1 and group[-1] == len(self.factors) - 1)
        rest = np.argsort(-shares)[1:2]
        if len(rest) and shares[rest[0]] >= INTERACTION:
            out.coupled = int(rest[0])
            out.coupled_name = self.levels[out.coupled].name
        whole, _ = self._geometry()[0]
        bottom, top = whole.start[0], whole.end[0]
        axis = top - bottom
        span = float(np.linalg.norm(axis))
        axis = axis / span
        if level == 0:
            # a global mode: where the struts store its energy, along the axis only (that of
            # bending is at the lateral faces of any section)
            w = np.zeros(self.frame.n_struts)
            for j in group:
                e = self.energies(int(j))
                if e.sum() > 0:
                    w += e / e.sum()
            mid = 0.5 * (
                self.frame.nodes[self.frame.struts[:, 0]]
                + self.frame.nodes[self.frame.struts[:, 1]]
            )
        else:
            # the members of the governing level, weighted by ψ², the modes of the cluster summed
            w = np.zeros(self.levels[level].n_members)
            for j in group:
                psi2 = (per_member[level] if j == k else self.scores(int(j), level)) ** 2
                if psi2.sum() > 0:
                    w += psi2 / psi2.sum()
            ends, _ = self._geometry()[level]
            mid = 0.5 * (ends.start + ends.end)
        z = (mid - bottom) @ axis / span
        width = self.frame.boundary_width()
        near_bottom = z * span < width
        near_top = (1.0 - z) * span < width
        near_end = near_bottom | near_top
        used = np.unique(self.frame.struts)
        near_face = _lateral_depth(self.frame.nodes[used], mid, bottom, axis) < width
        near_edge = near_end & near_face
        total_w = float(w.sum())
        n = len(w)

        def share(mask):
            return (float(w[mask].sum() / total_w) if total_w > 0 else 0.0), (
                float(mask.mean()) if n else 0.0
            )

        def localized(pair):
            weight, fraction = pair
            return (
                fraction < 0.9
                and weight >= LOCAL_SHARE
                and weight - fraction >= CONCENTRATION * (1.0 - fraction)
            )

        edges = share(near_edge)
        out.end_share, out.end_fraction = share(near_end)
        out.face_share, out.face_fraction = share(near_face)
        out.edge_share, out.edge_fraction = edges
        both = float(w[near_end].sum())
        out.bottom_share = float(w[near_bottom].sum() / both) if both > 0 else 0.5
        if level == 0:  # the participation of the slices of the axis, a boundary layer thick
            slices = np.minimum(
                (z * span / max(width, 1e-300)).astype(np.int64),
                max(int(span / max(width, 1e-300)), 1) - 1,
            )
            ws = np.bincount(np.maximum(slices, 0), weights=w)
            out.participation = (
                float(total_w**2 / (len(ws) * float(np.sum(ws**2)))) if total_w > 0 else 1.0
            )
        else:
            out.participation = (
                float(total_w**2 / (n * float(np.sum(w**2)))) if total_w > 0 else 1.0
            )
        out.span = _weighted_span(z, w)
        out.members = np.argsort(-w)[:10]
        across = level > 0
        out.in_core = bool(
            across and out.face_fraction < 0.9 and out.face_share <= 0.5 * out.face_fraction
        )
        if across and out.face_fraction < 0.9 and localized(edges):
            out.where = "edges"
        elif localized((out.end_share, out.end_fraction)):
            out.where = "ends"
        elif across and localized((out.face_share, out.face_fraction)):
            out.where = "faces"
        elif out.span[1] - out.span[0] >= SPREAD:
            out.where = "throughout"
        else:
            out.where = "inside"
        return out

    def energies(self, k: int) -> np.ndarray:
        """The elastic energy ``½ φᵀ K_e φ`` of each strut in mode ``k``."""
        mode = self.modes[int(k)]
        e = self.mesh.elements
        v = np.hstack([mode[e[:, 0]], mode[e[:, 1]]])
        energy = 0.5 * np.einsum("ij,ijk,ik->i", v, self.model.ke, v)
        return np.bincount(self.mesh.strut, weights=energy, minlength=self.frame.n_struts)

    def reports(self) -> list[ModeReport]:
        return [self.report(k) for k in range(len(self.factors))]

    def summary(self) -> dict:
        out = {
            "factors": [float(v) for v in self.factors],
            "levels": [level.name for level in self.levels],
            "modes": [r.to_dict() for r in self.reports()],
            "frame": self.frame.summary(),
        }
        out.update(self.info)
        return out

    def table(self) -> str:
        """One line per mode: its factor, the shares of the levels and where it lies."""
        names = [level.name for level in self.levels]
        head = (
            f"{'mode':>4}  {'factor':>12}  " + "  ".join(f"{n[:14]:>14}" for n in names) + "  where"
        )
        lines = [head]
        for r in self.reports():
            shares = "  ".join(f"{s:14.3f}" for s in r.shares)
            where = "global" if r.is_global else f"{r.name}: {r.where}"
            if r.coupled >= 0:
                where += f" + {'global' if r.coupled == 0 else r.coupled_name}"
            if r.multiplicity > 1:
                where += f" (x{r.multiplicity}{'+' if r.open_cluster else ''})"
            lines.append(f"{r.index + 1:>4}  {r.factor:12.6g}  {shares}  {where}")
        return "\n".join(lines)

    def plot(
        self,
        k: int = 0,
        ax=None,
        *,
        scale: float | None = None,
        color: str = "level",
        cmap: str = "viridis",
        linewidth: float = 1.2,
    ):
        """Mode ``k`` drawn in 3D (Matplotlib): the beams displaced by ``scale`` times it
        (by default a tenth of the size of the structure), coloured by the score of their
        member at the governing level (``level``), by the amplitude of the mode
        (``amplitude``) or by the axial force of the loads (``force``)."""
        from matplotlib import colormaps
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        mesh = self.mesh
        mode = self.modes[k]
        if ax is None:
            fig = Figure(figsize=(5, 6), layout="constrained")
            ax = fig.add_subplot(projection="3d")
        used = np.unique(mesh.elements)
        size = float(np.ptp(mesh.nodes[used], axis=0).max())
        scale = 0.1 * size if scale is None else float(scale)
        p = mesh.nodes + scale * mode[:, :3]
        lines = p[mesh.elements]
        report = self.report(k)
        if color == "level":
            level = self.levels[report.level]
            per = self.scores(k)[report.level]
            member = level.member[mesh.strut]
            values = np.where(member >= 0, per[np.maximum(member, 0)], 0.0)
        elif color == "amplitude":
            values = np.linalg.norm(mode[mesh.elements, :3], axis=2).mean(axis=1)
        elif color == "force":
            values = self.forces
        else:
            raise ValueError("plot: color level, amplitude or force")
        span = float(np.ptp(values)) if len(values) else 0.0
        t = (values - values.min()) / span if span > 0 else np.full(len(values), 0.5)
        ax.add_collection3d(
            Line3DCollection(lines, colors=colormaps[cmap](t), linewidths=linewidth)
        )
        lo, hi = p[used].min(axis=0), p[used].max(axis=0)
        mid, half = 0.5 * (lo + hi), 0.5 * float(np.max(hi - lo))
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid, strict=True):
            setter(c - half, c + half)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(report.describe().split(" (share")[0], fontsize=8)
        return ax

    def write_vtu(self, path, k: int = 0, *, scale: float = 0.0):
        """The beams as lines for ParaView (VTU) with mode ``k`` (point data ``mode``), the
        displacements of the loads (``u0``), the axial forces of the loads, the strut of
        each beam and the member of each level that holds it (``member_<level>``) and the
        score of that member in the mode (``score_<level>``); the nodes moved by ``scale``
        times the mode if asked."""
        from morphogen.io.vtk import write_vtu

        mesh = self.mesh
        mode = self.modes[k]
        points = mesh.nodes + scale * mode[:, :3]
        cells = {
            "axial_force": self.forces,
            "strut": mesh.strut.astype(np.int32),
            "radius": mesh.radius,
        }
        if mesh.flats is not None:
            cells["thickness"], cells["depth"] = mesh.flats.T
        for i, (level, per) in enumerate(zip(self.levels, self.scores(k), strict=True)):
            member = level.member[mesh.strut]
            cells[f"member_{i}"] = member.astype(np.int32)
            cells[f"score_{i}"] = np.where(member >= 0, per[np.maximum(member, 0)], 0.0)
        point_data = {"mode": mode[:, :3], "mode_rotation": mode[:, 3:], "u0": self.u0[:, :3]}
        return write_vtu(path, points, mesh.elements, 3, cells, point_data=point_data)


def linear_buckling(
    structure,
    conditions,
    material=None,
    *,
    units=None,
    modes: int = 6,
    elements: int = 4,
    shear="cowper",
    joints: str = "penalized",
    rule="angle",
    factor: float = PENALTY_FACTOR,
    fraction: float = END_FRACTION,
    axis=None,
    tol: float = 1e-10,
) -> BucklingResult:
    """The linear buckling of a lattice structure (or of a :class:`StrutFrame`) under
    ``conditions`` (:mod:`morphogen.lattices.conditions`; :func:`column_conditions` for a
    column): the lowest ``modes`` critical factors of the loads and their modes, each
    strut cut into ``elements`` Timoshenko beams (``shear``: ``"cowper"``, ``"none"`` or a
    coefficient) after its stiffened ``joints`` (``penalized``, ``rigid`` or ``none``, and
    their ``rule``, ``factor`` and ``fraction``), and the level of the hierarchy and the
    place of each mode (:meth:`BucklingResult.report`). ``material``: one for all the
    struts of a lattice structure, or a list by index; ``axis``: that of the structure as a
    whole (its ends the faces normal to it; by default the longest)."""
    t0 = time.perf_counter()
    frame = as_frame(structure, material, units=units, axis=axis)
    if not frame.levels:
        used = np.unique(frame.struts)
        start, end = end_faces(frame.nodes, used, axis or longest_axis(frame.nodes[used]))
        frame.levels = [Level.whole(frame.n_struts, start, end)]
    model = BucklingModel(
        frame, elements, shear=shear, joints=joints, rule=rule, factor=factor, fraction=fraction
    )
    u0, forces, free, lu = model.static(conditions)
    t1 = time.perf_counter()
    ke = model.assemble(model.ke)[free][:, free].tocsc()
    kg = model.assemble(model.geometric(forces))[free][:, free].tocsc()
    factors, vectors = _eigen(ke, kg, modes, lu, tol)
    t2 = time.perf_counter()
    shapes = np.zeros((len(factors), model.mesh.n_nodes, 6))
    for i in range(len(factors)):
        u = model.expand(vectors[:, i], free)
        peak = float(np.linalg.norm(u[:, :3], axis=1).max())
        u = u / (peak if peak > 0 else 1.0)
        j = int(np.argmax(np.abs(u[:, :3]).ravel()))
        if u[:, :3].ravel()[j] < 0:
            u = -u
        shapes[i] = u
    levels = [*frame.levels, _strut_level(frame)]
    result = BucklingResult(
        model, np.asarray(factors), shapes, u0, forces, levels, loads_of(conditions)
    )
    result.info = {
        "dofs": len(free),
        "beams": len(model.mesh.elements),
        "elements": int(elements),
        "joints": joints,
        "shear": "euler-bernoulli" if shear in (None, "none") else "timoshenko",
        "static_s": t1 - t0,
        "eigen_s": t2 - t1,
    }
    return result
