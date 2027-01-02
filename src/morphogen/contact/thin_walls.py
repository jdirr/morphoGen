"""Thin walls that touch: the walls of a honeycomb, a folded core or a foam that close on
one another as it is crushed.

The contact of :mod:`morphogen.contact.problem` tells the inside of a body from its outside
by the normals of its faces, and lets a point enter a face by a part of the thickness of what
lies behind. Walls a few hundredths of their length thick have next to nothing behind their
faces. Here a wall is its mid-surface and its thickness ``t``: a point of a mid-surface is in
contact when its distance ``d`` to another wall, on either side, falls below ``t``, and the
overlap ``g = t - d`` presses them apart by ::

    p = k g² / (2 r)    (g <= r),        p = k (g - r / 2)    (beyond)

the ramp ``r`` a fraction of ``t``, the stiffness ``k`` (a pressure per length) that of the
walls across their thickness, ``E / t``, by default. The pressure and its slope start from
zero: a linear law, whose slope jumps when a point touches, makes Newton's method go back and
forth between the two sides of the jump where many points graze a wall.

* **Points.** Four per element of the mid-surface (Gauss's), each with its share of the
  area at rest.
* **Walls.** The nearest points of the triangles of the other elements (two per element, by
  the regions of Ericson 2005). The triangles on one side of the wall of the point press it
  together, by one overlap ``G = (Σ g_j^16)^(1/16)``, a smooth maximum of theirs: with the
  nearest one alone, a point in the corner of two walls, as near to one as to the other, goes
  from the one to the other at each iteration, and no increment converges. The two sides
  count apart: a wall pressed between two others touches both.
* **Left out.** The elements that share a node with that of the point; and where two walls
  are already nearer than their thickness at rest (next to a joint), the distance that counts
  is 0.8 times that at rest.
* **Derivatives.** The energy ``Σ w ∫ p dG`` is a function of the positions of the nodes; its
  forces and its tangent, with the motion of the nearest point over its triangle, its edge or
  its corner, are exact and symmetric.

There is no friction between the walls (docs/theory.md, §518).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

#: The parts of a triangle where the nearest point lies: its corners, its edges (by their
#: two corners) or its face
_CORNER, _EDGES, _FACE = 0, {1: (0, 1), 2: (1, 2), 3: (0, 2)}, 4
_G = 1.0 / math.sqrt(3.0)
#: The power of the smooth maximum of the overlaps of a point
_POWER = 16
#: The functions of the four corners of an element at its four points
_SHAPES = np.array([[0.25 * (1 + cx * x) * (1 + cy * y)
                     for cx, cy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                    for x in (-_G, _G) for y in (-_G, _G)])  # fmt: skip


def nearest_on_triangles(points, corners) -> tuple[np.ndarray, np.ndarray]:
    """The nearest point of a triangle each (``corners``: m x 3 x 3) to ``points`` (m x 3):
    its barycentric coordinates, and where it lies (0 a corner; 1, 2, 3 the edges 0-1, 1-2,
    0-2; 4 the face)."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    ab, ac = b - a, c - a
    d1, d2 = dot(ab, points - a), dot(ac, points - a)
    d3, d4 = dot(ab, points - b), dot(ac, points - b)
    d5, d6 = dot(ab, points - c), dot(ac, points - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    n = len(points)
    weights, where = np.zeros((n, 3)), np.full(n, -1)
    one, zero = np.ones(n), np.zeros(n)

    def put(mask, values, kind):
        mask = mask & (where < 0)
        weights[mask], where[mask] = np.stack(values, axis=1)[mask], kind

    with np.errstate(divide="ignore", invalid="ignore"):
        put((d1 <= 0) & (d2 <= 0), (one, zero, zero), _CORNER)
        put((d3 >= 0) & (d4 <= d3), (zero, one, zero), _CORNER)
        s = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), (1 - s, s, zero), 1)
        put((d6 >= 0) & (d5 <= d6), (zero, zero, one), _CORNER)
        s = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), (1 - s, zero, s), 3)
        s = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & (d4 >= d3) & (d5 >= d6), (zero, 1 - s, s), 2)
        s = 1.0 / (va + vb + vc)
        put(np.ones(n, dtype=bool), (1 - (vb + vc) * s, vb * s, vc * s), _FACE)
    return weights, where


@dataclass
class _Near:
    """The points near a wall: the point, the triangle, the coordinates of the nearest point
    and where it lies, the vector to the point, its length, and the distance of contact."""

    point: np.ndarray
    triangle: np.ndarray
    weights: np.ndarray
    where: np.ndarray
    vector: np.ndarray
    distance: np.ndarray
    reach: np.ndarray

    def take(self, k) -> _Near:
        return _Near(*(getattr(self, f)[k] for f in self.__dataclass_fields__))


@dataclass
class WallForces:
    """The ``energy`` of the contact of the walls, the ``forces`` of its gradient (``3 n``),
    its ``stiffness`` (sparse; None when not asked, or without contact), the ``area`` of
    wall that touches and the deepest ``overlap``."""

    energy: float
    forces: np.ndarray
    stiffness: sp.csr_matrix | None
    area: float = 0.0
    overlap: float = 0.0


class WallContact:
    """The contact (see the module) of the walls of the ``elements`` (m x 8: a face of the
    wall, then the one that it faces, as those of
    :class:`~morphogen.shells.solid_shells.SolidShells`) at rest at ``nodes``, ``thickness``
    thick. ``stiffness``: the pressure per overlap; ``ramp``: the overlap, in thicknesses,
    over which it is reached."""

    def __init__(self, nodes, elements, thickness: float, stiffness: float, *,
                 ramp: float = 0.2) -> None:  # fmt: skip
        if not (thickness > 0.0 and stiffness > 0.0 and ramp > 0.0):
            raise ValueError("WallContact: a positive thickness, stiffness and ramp")
        self.thickness, self.stiffness = float(thickness), float(stiffness)
        self.ramp = float(ramp) * self.thickness
        self.elements = np.asarray(elements, dtype=np.int64)
        x = np.asarray(nodes, dtype=float)
        m = len(self.elements)
        middle = self._middle(x)
        across = np.cross(middle[:, 2] - middle[:, 0], middle[:, 3] - middle[:, 1])
        self.element = np.repeat(np.arange(m), 4)  # of each point
        self.weights = np.repeat(0.125 * np.linalg.norm(across, axis=1), 4)
        which = np.arange(m)
        self.triangles = np.concatenate([
            np.stack([which, np.full(m, 0), np.full(m, 1), np.full(m, 2)], axis=1),
            np.stack([which, np.full(m, 0), np.full(m, 2), np.full(m, 3)], axis=1)])  # fmt: skip
        belongs = sp.csr_matrix(
            (np.ones(8 * m), (np.repeat(which, 8), self.elements.ravel())), shape=(m, len(x))
        )
        linked = (belongs @ belongs.T).tocoo()
        self._linked = np.sort(linked.row.astype(np.int64) * m + linked.col)
        self._rest_corners = self._corners(middle)
        self._rest_points = self._points(middle)

    def _middle(self, x) -> np.ndarray:
        """The corners of the mid-surfaces (m x 4 x 3)."""
        return 0.5 * (x[self.elements[:, :4]] + x[self.elements[:, 4:]])

    def _points(self, middle) -> np.ndarray:
        return np.einsum("qa,mak->mqk", _SHAPES, middle).reshape(-1, 3)

    def _corners(self, middle) -> np.ndarray:
        return middle[self.triangles[:, :1], self.triangles[:, 1:]]

    def _near(self, points, corners, reach: float) -> _Near | None:
        """The pairs of a point and a triangle of an unlinked element nearer than ``reach``."""
        centres = corners.mean(axis=1)
        radius = np.linalg.norm(corners - centres[:, None], axis=2).max(axis=1)
        pairs = cKDTree(points).sparse_distance_matrix(
            cKDTree(centres), float(radius.max()) + reach, output_type="coo_matrix"
        )
        i, j = pairs.row, pairs.col
        keep = pairs.data <= radius[j] + reach
        i, j = i[keep], j[keep]
        key = self.element[i] * len(self.elements) + self.triangles[j, 0]
        place = np.minimum(np.searchsorted(self._linked, key), len(self._linked) - 1)
        keep = self._linked[place] != key
        i, j = i[keep], j[keep]
        if not len(i):
            return None
        weights, where = nearest_on_triangles(points[i], corners[j])
        vector = points[i] - np.einsum("na,nak->nk", weights, corners[j])
        distance = np.linalg.norm(vector, axis=1)
        keep = (distance < reach) & (distance > 0.0)
        if not np.any(keep):
            return None
        out = _Near(i, j, weights, where, vector, distance, np.full(len(i), reach))
        return out.take(keep)

    def _touching(self, x) -> tuple[_Near | None, np.ndarray, np.ndarray]:
        """The pairs that touch at the positions ``x``, the corners of the triangles, and the
        group of each pair: those of one point on one side of its wall."""
        middle = self._middle(x)
        corners = self._corners(middle)
        near = self._near(self._points(middle), corners, self.thickness)
        none = np.zeros(0, dtype=np.int64)
        if near is None:
            return None, corners, none
        # next to a joint, the walls are nearer than their thickness at rest
        rest, at = self._rest_points[near.point], self._rest_corners[near.triangle]
        weights, _ = nearest_on_triangles(rest, at)
        before = np.linalg.norm(rest - np.einsum("na,nak->nk", weights, at), axis=1)
        near.reach = np.minimum(self.thickness, 0.8 * before)
        near = near.take(near.distance < near.reach)
        if not len(near.point):
            return None, corners, none
        own = middle[self.element[near.point]]
        normal = np.cross(own[:, 2] - own[:, 0], own[:, 3] - own[:, 1])
        side = np.einsum("ij,ij->i", normal, near.vector) > 0.0
        return near, corners, np.unique(2 * near.point + side, return_inverse=True)[1]

    def _law(self, overlap):
        """The energy, the pressure and its slope (per unit area) of an overlap."""
        k, r = self.stiffness, self.ramp
        beyond = overlap > r
        energy = np.where(beyond, k * (0.5 * overlap * (overlap - r) + r * r / 6.0),
                          k * overlap**3 / (6.0 * r))  # fmt: skip
        pressure = np.where(beyond, k * (overlap - 0.5 * r), 0.5 * k * overlap**2 / r)
        return energy, pressure, np.where(beyond, k, k * overlap / r)

    def evaluate(self, positions, *, tangent: bool = True) -> WallForces:
        """The energy, the forces and the stiffness at the ``positions`` of the nodes."""
        x = np.asarray(positions, dtype=float)
        near, corners, group = self._touching(x)
        if near is None:
            return WallForces(0.0, np.zeros(x.size), None)
        m, groups = len(group), int(group.max()) + 1
        overlap = near.reach - near.distance
        deepest = np.zeros(groups)
        np.maximum.at(deepest, group, overlap)
        ratio = overlap / deepest[group]  # the smooth maximum, without underflow
        whole = np.bincount(group, ratio**_POWER) ** (1.0 / _POWER)
        ratio /= whole[group]  # g_j / G
        whole *= deepest
        energy, pressure, slope = self._law(whole)
        w = np.zeros(groups)
        w[group] = self.weights[near.point]
        # the distance as a function of the 4 corners of the point and the 3 of the triangle
        shares = np.concatenate([_SHAPES[near.point % 4], -near.weights], axis=1)
        unit = near.vector / near.distance[:, None]
        gradient = (shares[:, :, None] * unit[:, None, :]).reshape(m, 21)
        mine = self.elements[self.element[near.point]]
        other = self.elements[self.triangles[near.triangle, 0]]
        at = self.triangles[near.triangle, 1:]
        faces = [np.concatenate([mine[:, 4 * s:4 * s + 4],
                                 np.take_along_axis(other, at + 4 * s, axis=1)], axis=1)
                 for s in (0, 1)]  # fmt: skip
        dofs = (3 * np.concatenate(faces, axis=1)[:, :, None] + np.arange(3)).reshape(m, 42)
        # of G: each of the two faces has half of the move of the mid-surface
        slopes = -0.5 * (ratio ** (_POWER - 1))[:, None] * np.tile(gradient, (1, 2))
        press = w * pressure
        forces = np.bincount(dofs.ravel(), (press[group, None] * slopes).ravel(),
                             minlength=x.size)  # fmt: skip
        out = WallForces(float(w @ energy), forces, None, float(w.sum()), float(deepest.max()))
        if tangent:
            n = x.size
            second = self._curvature(near, corners[near.triangle], shares, gradient)
            bend = press[group] * (_POWER - 1) * ratio ** (_POWER - 2) / whole[group]
            local = bend[:, None, None] * gradient[:, :, None] * gradient[:, None, :]
            local -= (press[group] * ratio ** (_POWER - 1))[:, None, None] * second
            local = 0.25 * np.tile(local, (1, 2, 2))
            rows, columns = np.repeat(dofs, 42, axis=1), np.tile(dofs, (1, 42))
            pairs = sp.csr_matrix((local.ravel(), (rows.ravel(), columns.ravel())), shape=(n, n))
            moves = sp.csr_matrix(
                (slopes.ravel(), (np.repeat(group, 42), dofs.ravel())), shape=(groups, n)
            )
            factor = w * slope - press * (_POWER - 1) / whole
            out.stiffness = pairs + moves.T @ sp.diags(factor) @ moves
        return out

    @staticmethod
    def _curvature(near: _Near, corners, shares, gradient) -> np.ndarray:
        """The second derivatives of the distances (m x 21 x 21): the nearest point moves
        over its face (two parameters) or along its edge (one)."""
        m = len(near.point)
        second = np.einsum("na,nb,ij->naibj", shares, shares, np.eye(3)).reshape(m, 21, 21)
        moves = np.zeros((m, 3, 2))  # of the coordinates on the triangle
        moves[near.where == _FACE] = np.array([(-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)])
        for kind, (a, b) in _EDGES.items():
            on = near.where == kind
            moves[on, a, 0], moves[on, b, 0] = -1.0, 1.0
        along = np.einsum("nap,nak->nkp", moves, corners)
        metric = np.einsum("nkp,nkq->npq", along, along)
        metric[near.where != _FACE, 1, 1] = 1.0
        metric[near.where == _CORNER, 0, 0] = 1.0
        mixed = np.einsum("na,nkp->npak", shares, along)
        mixed[:, :, 4:, :] += np.einsum("nap,nk->npak", moves, near.vector)
        mixed = mixed.reshape(m, 2, 21)
        second -= np.einsum("npa,npq,nqb->nab", mixed, np.linalg.inv(metric), mixed)
        second -= gradient[:, :, None] * gradient[:, None, :]
        return second / near.distance[:, None, None]

    def crossed(self, before, after) -> bool:
        """Whether a point went through a wall between the positions ``before`` and ``after``:
        a point that faced the inside of a triangle from nearer than twice the thickness and
        faces it from its other side."""
        middle = self._middle(np.asarray(before, dtype=float))
        corners = self._corners(middle)
        near = self._near(self._points(middle), corners, 2.0 * self.thickness)
        if near is None:
            return False
        near = near.take(near.where == _FACE)
        if not len(near.point):
            return False
        middle = self._middle(np.asarray(after, dtype=float))
        moved, points = self._corners(middle)[near.triangle], self._points(middle)[near.point]
        _, where = nearest_on_triangles(points, moved)

        def side(p, c):
            normal = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
            return np.einsum("ij,ij->i", normal, p - c[:, 0]) > 0.0

        flipped = side(points, moved) != side(self._points(self._middle(np.asarray(before)))[
            near.point], corners[near.triangle])  # fmt: skip
        return bool(np.any(flipped & (where == _FACE)))
