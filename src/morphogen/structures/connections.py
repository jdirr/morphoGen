"""The connections that join a point to faces of a part and add no stiffness: a component
that the part carries (a mass at its centre of gravity), or a force that acts away from the
faces that bear it.

**Motion of the point.** The faces ``S`` of area ``A``, their centroid ``c`` and ``y = x -
c``. The rigid motion that follows best the displacements ``u`` of the faces (least squares
over their area) has the translation and the rotation::

    t = 1/A ∫ u dA        θ = T⁻¹ ∫ y × u dA        T = ∫ (|y|² I - y yᵀ) dA

and the point ``p`` moves by ``u_p = t + θ × (p - c)``. With the shape functions of the
faces, ``u_p = B u`` is linear in the displacements of their nodes.

**Forces.** A force ``F`` at the point does the work ``Fᵀ u_p``, so that the faces bear the
nodal forces ``Bᵀ F``: the traction ``F / A + (T⁻¹ M) × y`` of resultant ``F`` and of moment
``M = (p - c) × F`` about their centroid. It is linear in the position, as the stress of a
beam in tension and bending. A mass ``m`` at the point adds ``m Bᵀ B`` to the mass matrix.

The faces deform freely: only their mean motion is tied to the point. This is the
load-distributing connection of the finite element codes (RBE3, distributing coupling),
its weights those of the integrals over the faces, so that it depends on the faces and not
on their mesh. A connection that keeps the faces rigid (RBE2, kinematic coupling) would
stiffen the part.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


def _cross(v) -> np.ndarray:
    """The matrix ``[v]×`` of the cross products by ``v`` (... x 3 -> ... x 3 x 3)."""
    v = np.asarray(v, dtype=float)
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


@dataclass(frozen=True)
class Connection:
    """A point joined to faces (see the module; :func:`connect`): the ``point``, the
    ``nodes`` of the faces (k), the weights ``translation`` (k) and the blocks ``rotation``
    (k x 3 x 3) of the mean rigid motion, ``t = Σ translation_a u_a`` and ``θ = Σ rotation_a
    u_a``, the ``centre`` and the ``area`` of the faces, and their ``spread`` ``∫ y yᵀ dA``."""

    point: np.ndarray
    nodes: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    centre: np.ndarray
    area: float
    spread: np.ndarray | None = None

    @cached_property
    def matrix(self) -> np.ndarray:
        """The blocks of ``B`` (k x 3 x 3): the displacement of the point under that of each
        node."""
        arm = _cross(self.point - self.centre)
        return self.translation[:, None, None] * np.eye(3) - arm @ self.rotation

    def motion(self, u: np.ndarray) -> np.ndarray:
        """The displacement of the point (3, or 3 x m) under the displacements ``u`` of
        all the nodes (n x 3, or n x 3 x m)."""
        return np.tensordot(self.matrix, np.asarray(u)[self.nodes], axes=([0, 2], [0, 1]))

    def loads(self, force, n_nodes: int) -> np.ndarray:
        """The nodal forces (n x 3, or n x 3 x m) of a ``force`` (3, or 3 x m) at the point."""
        force = np.asarray(force, dtype=float)
        out = np.zeros((int(n_nodes), 3, *force.shape[1:]))
        out[self.nodes] = np.tensordot(self.matrix, force, axes=([1], [0]))
        return out


def connect(nodes, faces, shapes, areas, point) -> Connection:
    """The connection of a ``point`` to ``faces`` (k x a, the indices of their nodes) of the
    ``nodes`` (n x 3), given the shape functions of the faces at their points of integration
    (``shapes``, q x a) and the areas of these points (``areas``, k x q)."""
    nodes = np.asarray(nodes, dtype=float)
    faces, point = np.asarray(faces), np.asarray(point, dtype=float)
    areas = np.asarray(areas, dtype=float)
    area = float(areas.sum())
    if not area > 0.0:
        raise ValueError("connect: faces of positive area")
    x = np.einsum("qa,kad->kqd", shapes, nodes[faces])
    centre = np.einsum("kq,kqd->d", areas, x) / area
    y = x - centre
    spread = np.einsum("kq,kqd,kqe->de", areas, y, y)
    inertia = np.trace(spread) * np.eye(3) - spread
    if np.linalg.cond(inertia) > 1e12:
        raise ValueError("connect: faces wider than a line (their rotation is not defined)")
    weight = np.einsum("kq,qa->ka", areas, shapes)
    moment = np.einsum("kq,qa,kqd->kad", areas, shapes, y)
    own, index = np.unique(faces, return_inverse=True)
    index = index.reshape(faces.shape)
    w, m = np.zeros(len(own)), np.zeros((len(own), 3))
    np.add.at(w, index, weight)
    np.add.at(m, index, moment)
    return Connection(point=point, nodes=own, translation=w / area,
                      rotation=np.linalg.inv(inertia) @ _cross(m), centre=centre,
                      area=area, spread=spread)  # fmt: skip


__all__ = ["Connection", "connect"]
