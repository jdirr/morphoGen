"""Orientation relationships between a parent crystal and the crystals that a phase
transformation makes in it, and their variants.

An orientation relationship pairs a plane and a direction of the parent with a plane and a
direction of the product, ``(hkl)_p ∥ (hkl)_c`` and ``[uvw]_p ∥ [uvw]_c``: the rotation ``T``
from the axes of the parent crystal to those of the product (``v_c = T v_p``) takes the
orthonormal frame of the parent pair onto that of the product pair. Each rotation ``S`` of the
point group of the parent gives a variant ``T S``; two variants are the same crystal when they
differ by a rotation of the point group of the product, ``T S' = C T S``. In a parent crystal
of orientation ``g_p`` (crystal = ``g`` sample), the variant ``T_i`` is the crystal
``g_c = T_i g_p``, and the parent plane of the relationship of that variant is ``S_iᵀ n_p``.

The relationships here:

* ``KS``, Kurdjumov–Sachs (1930): ``{111}γ ∥ {011}α``, ``<-101>γ ∥ <-1-11>α``: 24 variants, the
  martensite and bainite of steels, in four groups of six on one close-packed plane of the
  austenite (the packets of lath martensite), each of six forming three pairs of the
  smallest disorientation (the sub-blocks of a block, 10.5°);
* ``NW``, Nishiyama–Wassermann (1934): ``{111}γ ∥ {011}α``, ``<-211>γ ∥ <0-11>α``: 12 variants;
* ``Burgers`` (1934): ``{110}β ∥ (0001)α``, ``<-1-11>β ∥ <11-20>α``: 12 variants, the α of
  titanium alloys in their β grains (hexagonal α, its axis c along the third axis).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from morphogen.orientations import _lattice_rotations as _rotations

RELATIONSHIPS = {
    # name: (parent lattice, product lattice, parent plane, parent direction, product plane,
    #        product direction), in the Cartesian axes of each crystal (hexagonal: a1 along x)
    "KS": ("cubic", "cubic", (1, 1, 1), (-1, 0, 1), (0, 1, 1), (-1, -1, 1)),
    "NW": ("cubic", "cubic", (1, 1, 1), (-2, 1, 1), (0, 1, 1), (0, -1, 1)),
    "Burgers": ("cubic", "hexagonal", (1, 1, 0), (-1, 1, 1), (0, 0, 1), (1, 0, 0)),
}


def _frame(normal, direction) -> np.ndarray:
    """The orthonormal frame (rows) of a plane and a direction in it."""
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    d = np.asarray(direction, dtype=float)
    d -= (d @ n) * n
    d /= np.linalg.norm(d)
    return np.stack([d, np.cross(n, d), n])


def relationship(name: str) -> np.ndarray:
    """The rotation ``T`` of an orientation relationship: ``v_product = T v_parent``."""
    if name not in RELATIONSHIPS:
        raise ValueError(f"relationship: one of {', '.join(RELATIONSHIPS)}, got {name!r}")
    _, _, n_p, d_p, n_c, d_c = RELATIONSHIPS[name]
    if np.dot(n_p, d_p) != 0 or np.dot(n_c, d_c) != 0:
        raise ValueError(f"{name}: the direction of each pair lies in its plane")
    return _frame(n_c, d_c).T @ _frame(n_p, d_p)


def _misorientation(a, b, product_ops) -> float:
    """The smallest angle (radians) of ``b aᵀ`` over the symmetries of the product."""
    d = b @ a.T
    best = -1.0
    for c in product_ops:
        best = max(best, 0.5 * (np.trace(c @ d) - 1.0))
    return math.acos(min(1.0, max(-1.0, best)))


def variants(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The distinct variants of a relationship: their rotations ``T_i`` (``v_c = T_i v_p``,
    in the axes of the parent crystal) and the parent plane of each (``S_iᵀ n_p``, unit)."""
    parent, product, n_p, _, _, _ = RELATIONSHIPS[name]
    T = relationship(name)
    p_ops = _rotations(parent)
    c_ops = _rotations(product)
    n_p = np.asarray(n_p, dtype=float) / np.linalg.norm(n_p)
    out, planes = [], []
    for S in p_ops:
        V = T @ S
        if any(_misorientation(V, W, c_ops) < 1e-6 for W in out):
            continue
        out.append(V)
        planes.append(S.T @ n_p)
    return np.asarray(out), np.asarray(planes)


def plane_groups(planes) -> np.ndarray:
    """The group of each variant by its parent plane (up to its sign): the close-packed
    groups of the variants of KS and NW (four), the {110} of Burgers (six)."""
    planes = np.asarray(planes, dtype=float)
    keys: list[np.ndarray] = []
    out = np.empty(len(planes), dtype=np.int64)
    for i, n in enumerate(planes):
        for k, m in enumerate(keys):
            if abs(abs(n @ m) - 1.0) < 1e-9:
                out[i] = k
                break
        else:
            keys.append(n)
            out[i] = len(keys) - 1
    return out


def variant_pairs(name: str) -> list[tuple[int, int]]:
    """The pairs of variants of one parent plane of the smallest disorientation between them:
    the sub-blocks of a block of lath martensite (10.5° for KS)."""
    T, planes = variants(name)
    groups = plane_groups(planes)
    c_ops = _rotations(RELATIONSHIPS[name][1])
    pairs = []
    for g in np.unique(groups):
        members = list(np.flatnonzero(groups == g))
        while len(members) >= 2:
            best = None
            for a, b in itertools.combinations(members, 2):
                angle = _misorientation(T[a], T[b], c_ops)
                if best is None or angle < best[0] - 1e-9:
                    best = (angle, a, b)
            _, a, b = best
            pairs.append((int(a), int(b)))
            members.remove(a)
            members.remove(b)
    return pairs


def disorientation_angle(name: str, i: int, j: int) -> float:
    """The disorientation (degrees) of two variants of a relationship."""
    T, _ = variants(name)
    return math.degrees(_misorientation(T[i], T[j], _rotations(RELATIONSHIPS[name][1])))


def product_orientations(parent_g, transforms) -> np.ndarray:
    """The crystals ``g_c = T_i g_p`` (rotation matrices) of variants ``T_i`` in parents of
    orientations ``g_p`` (one each, or one for all)."""
    g = np.asarray(parent_g, dtype=float).reshape(-1, 3, 3)
    t = np.asarray(transforms, dtype=float).reshape(-1, 3, 3)
    return np.einsum("nij,njk->nik", t, g)
