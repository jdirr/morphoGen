"""The joints of a lattice structure of beams: the stiffened ends of each strut at its two
nodes, where the struts of a solid lattice overlap and its beams are too soft.

At each end of a strut, among the other struts at its node, the angle ``γ`` between their
directions leaving the node and the radius ``r_k`` of each give the length

    L_p = max_k r_k / tan(γ_k / 2)

over the neighbours ``k`` (Cadart et al. 2025): the length along the strut over which a
cylinder of radius ``r_k`` at the angle ``γ_k`` overlaps it, the larger as the angle is
smaller. An end has no joint (``L_p = 0``) at a free node, or when its neighbours are all
aligned with it (``γ`` above :data:`ALIGNED`). Instead of that rule (``rule="angle"``), a
number ``c`` gives the ends of joints ``c r``, ``r`` the radius of the strut (the rigid
joints of :mod:`morphogen.homogenization.frames` at ``c = 1``). The two ends of a strut
together take at most :data:`END_FRACTION` of its length: beyond, both are scaled down.

The ends are, along their length (``joints``):

``none``
    as the rest of the strut (plain beams);
``penalized``
    beams of the radius ``f r``, ``f`` = :data:`PENALTY_FACTOR` (the penalization of
    Cadart et al. 2025, whose factor 1.5 fits solid lattices of many cells), or a factor of
    its own for each strut (:mod:`morphogen.lattices.jointfit` fits it on the solid cell);
``rigid``
    rigid: the strut flexible between them only.

For a periodic cell, the struts at the periodic images of a node meet at that node (the
argument ``groups``: the index of its class for each node).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The kinds of joints
JOINTS = ("none", "penalized", "rigid")
#: The factor of the radius of the penalized ends (Cadart et al. 2025)
PENALTY_FACTOR = 1.5
#: The largest part of a strut that its two stiffened ends take together
END_FRACTION = 0.9
#: The angle (degrees) beyond which two struts at a node are aligned: no joint between them
ALIGNED = 170.0
#: The angle (degrees) below which two ends are the same strut (two images of a strut
#: of a periodic cell)
SAME = 1e-3
#: The relative difference below which two lengths of the rule at an end are equal
TIE = 1e-12


def _no_ties():
    return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)


@dataclass
class Joints:
    """The joints of the struts: their ``kind`` (:data:`JOINTS`), the ``lengths`` of the
    stiffened ends of each strut at its first and second node (m x 2, after the scaling to
    :data:`END_FRACTION`), those of the rule (``raw``), the strut whose radius sets each
    (``neighbour``, -1: none or a rule ``c r``), the derivative of each raw length with
    respect to that radius (``slope``: ``1 / tan(γ / 2)``), the ``factor`` of the radius
    of the penalized ends and the ``rule``; ``ties``: the ends (``2 s + side``), the
    neighbours that reach the largest length there and their shares of its derivative (the
    neighbours at equal lengths share it: the largest length is not differentiable there,
    and the shares give its derivative along any change of their radii together)."""

    kind: str
    lengths: np.ndarray
    raw: np.ndarray
    neighbour: np.ndarray
    slope: np.ndarray
    factor: float | np.ndarray = PENALTY_FACTOR
    rule: object = "angle"
    fraction: float = END_FRACTION
    ties: tuple = field(default_factory=_no_ties)

    @property
    def scale(self) -> np.ndarray:
        """The factor of the raw lengths of each strut (1, or below where they exceed
        :data:`END_FRACTION` of it)."""
        total = self.raw.sum(axis=1)
        return np.where(total > 0, self.lengths.sum(axis=1) / np.where(total > 0, total, 1), 1.0)

    def summary(self) -> dict:
        has = self.lengths > 0
        out = {"joints": self.kind, "rule": self.rule, "ends": int(has.sum())}
        if self.kind == "penalized":
            f = np.asarray(self.factor)
            if f.ndim == 0:
                out["factor"] = float(f)
            else:
                out.update(factor=float(f.mean()), factor_min=float(f.min()),
                           factor_max=float(f.max()))  # fmt: skip
        if has.any():
            out["mean_length"] = float(self.lengths[has].mean())
        return out


def end_factor(factor, n_struts: int):
    """The factor of the radius of the penalized ends: one value, or one per strut."""
    f = np.asarray(factor, dtype=float)
    if f.ndim == 0:
        return float(f)
    if f.shape != (int(n_struts),):
        raise ValueError(f"joints: one factor, or one for each of the {n_struts} struts")
    return f.copy()


def end_pairs(struts: np.ndarray, groups: np.ndarray | None = None):
    """The ordered pairs of distinct ends of struts at the same node (``2 s + side`` the end
    ``side`` of strut ``s``; nodes of the same group of ``groups`` alike)."""
    node_of = struts.ravel() if groups is None else np.asarray(groups)[struts.ravel()]
    order = np.argsort(node_of, kind="stable")
    sorted_nodes = node_of[order]
    count = np.bincount(sorted_nodes) if len(sorted_nodes) else np.zeros(0, dtype=np.int64)
    start = np.concatenate([[0], np.cumsum(count)[:-1]]) if len(count) else count
    rep = count[sorted_nodes]
    first = np.repeat(np.arange(len(order)), rep)
    offset = np.arange(int(rep.sum())) - np.repeat(np.cumsum(rep) - rep, rep)
    second = start[sorted_nodes[first]] + offset
    keep = first != second
    return order[first[keep]], order[second[keep]]


def end_directions(vectors: np.ndarray) -> np.ndarray:
    """The unit direction of each end of struts of ``vectors`` leaving its node (2m x 3)."""
    d = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    return np.stack([d, -d], axis=1).reshape(-1, 3)


def joint_lengths(
    nodes,
    struts,
    radii,
    *,
    kind: str = "penalized",
    rule="angle",
    factor=PENALTY_FACTOR,
    fraction: float = END_FRACTION,
    groups=None,
    vectors=None,
) -> Joints:
    """The joints of struts (see the module): ``kind`` (:data:`JOINTS`), ``rule``
    (``"angle"``, or a number ``c``: ends of length ``c r``), ``factor`` of the radius of
    the penalized ends (one, or one per strut), ``fraction`` of a strut its ends take at
    most, ``groups`` of the nodes of a periodic cell, ``vectors`` of the struts (by default
    from their first node to their second; those of a periodic cell cross its faces)."""
    if kind not in JOINTS:
        raise ValueError(f"joints: one of {', '.join(JOINTS)}, got {kind!r}")
    nodes = np.asarray(nodes, dtype=float)
    struts = np.asarray(struts, dtype=np.int64).reshape(-1, 2)
    m = len(struts)
    radii = np.broadcast_to(np.asarray(radii, dtype=float), (m,))
    zeros = np.zeros((m, 2))
    none = np.full((m, 2), -1, dtype=np.int64)
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("joints: fraction in (0, 1)")
    factor = end_factor(factor, m)
    if kind == "penalized" and not np.all(np.asarray(factor) > 1.0):
        raise ValueError("joints: the factor of the penalized ends above 1")
    if kind == "none" or m == 0:
        return Joints(kind, zeros, zeros.copy(), none, zeros.copy(), factor, rule, float(fraction))
    if vectors is None:
        vectors = nodes[struts[:, 1]] - nodes[struts[:, 0]]
    vectors = np.asarray(vectors, dtype=float).reshape(-1, 3)
    directions = end_directions(vectors)
    a, b = end_pairs(struts, groups)
    cosine = np.clip(np.einsum("ij,ij->i", directions[a], directions[b]), -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    valid = (angle > SAME) & (angle <= ALIGNED)
    a, b, angle = a[valid], b[valid], angle[valid]
    joined = np.zeros(2 * m, dtype=bool)
    joined[a] = True
    raw = np.zeros(2 * m)
    neighbour = np.full(2 * m, -1, dtype=np.int64)
    slope = np.zeros(2 * m)
    if isinstance(rule, str):
        if rule != "angle":
            raise ValueError("joints: rule 'angle' or a number c (ends of c r)")
        inv_tan = 1.0 / np.tan(np.radians(angle) / 2.0)
        length = radii[b // 2] * inv_tan
        # the largest of each end: sorted by end, then by length
        order = np.lexsort((length, a))
        last = np.r_[a[order][1:] != a[order][:-1], True] if len(order) else order
        best = order[last]
        raw[a[best]] = length[best]
        neighbour[a[best]] = b[best] // 2
        slope[a[best]] = inv_tan[best]
        # the neighbours at the largest length share its derivative
        top = length >= raw[a] * (1.0 - TIE)
        count = np.bincount(a[top], minlength=2 * m)
        ties = (a[top], b[top] // 2, inv_tan[top] / count[a[top]])
    else:
        c = float(rule)
        if not np.isfinite(c) or c < 0:
            raise ValueError("joints: the rule c of ends c r non-negative")
        ends = np.flatnonzero(joined)
        raw[ends] = c * radii[ends // 2]
        ties = _no_ties()
    raw = raw.reshape(m, 2)
    lengths_of = np.linalg.norm(vectors, axis=1)
    total = raw.sum(axis=1)
    cap = float(fraction) * lengths_of
    scale = np.where(total > cap, cap / np.where(total > 0, total, 1.0), 1.0)
    return Joints(
        kind,
        raw * scale[:, None],
        raw,
        neighbour.reshape(m, 2),
        slope.reshape(m, 2),
        factor,
        rule,
        float(fraction),
        ties,
    )


def length_derivatives(joints: Joints, lengths: np.ndarray):
    """The derivatives of the lengths of the ends of each strut (after the scaling to
    :data:`END_FRACTION`, ``L_e = raw_e`` or ``f l raw_e / (raw_1 + raw_2)``) with respect
    to the raw length of each end ``e`` (m x 2 each): that of the same end, ``d L_e / d
    raw_e``, and that of the other end, ``d L_o / d raw_e``."""
    raw = joints.raw
    total = raw.sum(axis=1)
    cap = joints.fraction * np.asarray(lengths, dtype=float)
    capped = (total > cap)[:, None]
    safe = np.where(total > 0, total, 1.0)[:, None]
    same = np.where(capped, cap[:, None] * raw[:, ::-1] / safe**2, 1.0)
    other = np.where(capped, -cap[:, None] * raw[:, ::-1] / safe**2, 0.0)
    return same, other
