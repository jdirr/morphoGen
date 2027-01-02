"""The particles of a phase by their height: how much of it each slab of a scan holds, and how
its particles lie there.

Layered materials (a printed concrete, a laminate, a casting that settles) change through each
layer: their pores are larger near one face, and lie along another direction. This module cuts
an image into slabs across an axis, over its whole height or folded on the height of a layer
(:func:`orientation_profile`), and gives for each slab

* the **fraction** of the phase (its voxels, whatever particle they belong to);
* the **orientation tensor** ``<u ⊗ u>`` of the longest axes of the particles whose centroids lie
  in the slab, weighted by their volumes (or by their numbers);
* the **angle in the plane of the slab** of each particle, that of its shadow: the larger axis of
  the second moments of the particle seen along the axis of the slabs. From these angles ``θ``,
  which are axes and not arrows, the mean of ``exp(2 i θ)``: its modulus is the ``order`` of the
  slab (0: any direction alike, 1: all along one), half its argument their mean ``direction``;
* whether that order is **more than chance** (:func:`planar_order`): the probability that as many
  particles of the same weights, turned at random, have an order as high. A few large particles
  carry most of the volume, and give an order well above 0 without any preferred direction: of
  ``n`` particles, ``(Σ w)² / Σ w²`` count.

:func:`change_with_height` tells whether the slabs differ from one another: the particles are
dealt out again at random between them.

The angles come from second moments and not from the longest distance between two voxels (the
Feret diameter). On a grid that distance prefers some directions: among flat pores turned at
random and a few voxels long, it puts from 19 to 60 % of them between 30 and 60 degrees, where a
third belongs; their second moments put 32 to 36 % there. Particles of a few voxels have no
direction to measure all the same: leave them out (``min_radius``, two voxels or more).

References: Mardia & Jupp, *Directional Statistics* (Wiley, 2000), for the resultant of axes and
the test of Rayleigh; Kluyver, *Proc. K. Akad. Wet. Amsterdam* 8 (1905) 341-350, for the law of a
walk of unequal steps in random directions, which the tests of the module compare with.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen.morphology.segmentation import ParticleShapes, as_image, particle_shapes
from morphogen.orientations import orientation_tensors

#: The classes of the angle to the reference direction (degrees) of :class:`OrientationProfile`
ANGLE_CLASSES = (0.0, 30.0, 60.0, 90.0)


def _resultant(angles, weights) -> complex:
    """The weighted sum of ``exp(2 i θ)`` (``angles`` in degrees) over that of the weights."""
    return complex(np.sum(weights * np.exp(2j * np.radians(angles))) / np.sum(weights))


def _checked(angles, weights) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(angles, dtype=float).reshape(-1)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if w.shape != a.shape or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("one non-negative weight for each angle")
    keep = (w > 0) & np.isfinite(a)
    return a[keep], w[keep]


def planar_order(angles, weights=None, *, draws: int = 9999, seed: int = 0) -> tuple[float, float]:
    """The order of axes in a plane (``angles`` in degrees, modulo 180), ``|Σ w exp(2 i θ)| /
    Σ w``, and the probability that axes of the same ``weights`` without a preferred direction
    have an order as high: the share of ``draws`` random turns of each (one added to both
    counts, so that it is never 0). NaN for both without an axis; the probability is 1 for one
    alone."""
    a, w = _checked(angles, weights)
    if not len(a):
        return math.nan, math.nan
    order = abs(_resultant(a, w))
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    above = done = 0
    while done < int(draws):
        k = min(int(draws) - done, max(1, 2_000_000 // len(w)))
        turns = rng.uniform(0.0, 2.0 * math.pi, (k, len(w)))
        found = np.hypot(np.cos(turns) @ w, np.sin(turns) @ w)
        above += int(np.count_nonzero(found >= order * (1.0 - 1e-12)))
        done += k
    return order, (1.0 + above) / (1.0 + done)


def change_with_height(
    angles, slabs, weights=None, *, draws: int = 9999, seed: int = 0
) -> tuple[float, float]:
    """Whether the axes of several ``slabs`` (the index of that of each axis) lie otherwise: the
    spread of their mean ``exp(2 i θ)`` about that of all, ``Σ_s W_s |z_s - z|² / Σ_s W_s`` with
    ``W_s`` the weight of a slab, and the probability of a spread as high when the axes, each
    with its weight, are dealt out at random between the slabs."""
    a = np.asarray(angles, dtype=float).reshape(-1)
    s = np.asarray(slabs).reshape(-1)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if not len(a) == len(s) == len(w):
        raise ValueError("one slab and one weight for each angle")
    keep = (w > 0) & np.isfinite(a)
    a, w = _checked(a[keep], w[keep])
    _, s = np.unique(s[keep], return_inverse=True)
    groups = int(s.max()) + 1 if len(s) else 0
    if groups < 2:
        return 0.0, 1.0
    z = w * np.exp(2j * np.radians(a))

    def spread(order: np.ndarray) -> np.ndarray:
        """Of each row of ``order``, a permutation of the axes."""
        shape = (len(order), groups)
        cell = (np.arange(len(order))[:, None] * groups + s[None, :]).ravel()
        size = shape[0] * shape[1]
        total = np.bincount(cell, w[order].ravel(), size)
        x = np.bincount(cell, z.real[order].ravel(), size)
        y = np.bincount(cell, z.imag[order].ravel(), size)
        each = (x * x + y * y) / total
        return each.reshape(shape).sum(axis=1) / w.sum() - abs(z.sum() / w.sum()) ** 2

    found = float(spread(np.arange(len(a))[None, :])[0])
    rng = np.random.default_rng(seed)
    above = done = 0
    while done < int(draws):
        k = min(int(draws) - done, max(1, 1_000_000 // len(a)))
        order = np.argsort(rng.random((k, len(a))), axis=1)
        above += int(np.count_nonzero(spread(order) >= found - 1e-12))
        done += k
    return max(found, 0.0), (1.0 + above) / (1.0 + done)


@dataclass(frozen=True)
class OrientationProfile:
    """The particles of a phase by the slab of their centroid (:func:`orientation_profile`), one
    row a slab: its ``edges`` (one more than the slabs, along ``axis`` from the origin of the
    layers), the ``fractions`` of the phase, the ``counts`` of its particles, their ``effective``
    numbers (``(Σ w)² / Σ w²``), the orientation ``tensors`` of their longest axes, the ``shares``
    of the angle to the reference direction in the :data:`ANGLE_CLASSES`, its mean
    (``mean_angles``), the ``orders`` in the plane, the mean ``directions`` (degrees from the
    reference, from -90 to 90) and the ``p_values`` of no preferred direction. ``change`` is the
    probability that the slabs differ no more than by chance (:func:`change_with_height`)."""

    axis: int
    edges: np.ndarray
    fractions: np.ndarray
    counts: np.ndarray
    effective: np.ndarray
    tensors: np.ndarray
    shares: np.ndarray
    mean_angles: np.ndarray
    orders: np.ndarray
    directions: np.ndarray
    p_values: np.ndarray
    change: float

    def __len__(self) -> int:
        return len(self.fractions)


def shadow_angles(shapes: ParticleShapes, axis: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """The angle (degrees, from -90 to 90) of each particle seen along ``axis``, from the first of
    the two other axes of the image to the second, and how elongated it looks: the larger over
    the smaller semi-axis of its shadow."""
    first, second = (a for a in range(3) if a != int(axis))
    u, size = shapes.axes, shapes.semi_axes**2
    m = np.einsum("nk,nik,njk->nij", size, u, u)
    xx, yy, xy = m[:, first, first], m[:, second, second], m[:, first, second]
    angle = 0.5 * np.degrees(np.arctan2(2.0 * xy, xx - yy))
    half, gap = 0.5 * (xx + yy), np.hypot(0.5 * (xx - yy), xy)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.sqrt((half + gap) / np.maximum(half - gap, 0.0))
    return angle, ratio


def _edges(slabs, low: float, high: float) -> np.ndarray:
    if np.ndim(slabs) == 0:
        if int(slabs) < 1:
            raise ValueError("slabs: 1 or more")
        return np.linspace(low, high, int(slabs) + 1)
    edges = np.asarray(slabs, dtype=float).reshape(-1)
    if len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("slabs: their number, or increasing heights (two at least)")
    if edges[0] < low - 1e-9 * (high - low) or edges[-1] > high + 1e-9 * (high - low):
        raise ValueError(f"slabs: heights from {low:g} to {high:g}")
    return edges


def orientation_profile(
    image,
    phase: int = 1,
    *,
    axis: int = 2,
    slabs=4,
    layer: float | None = None,
    origin: float | None = None,
    reference: int | None = None,
    weights: str = "volume",
    min_radius: float = 0.0,
    min_elongation: float = 1.0,
    separate: bool = True,
    shapes: ParticleShapes | None = None,
    draws: int = 9999,
    seed: int = 0,
) -> OrientationProfile:
    """The particles of ``phase`` by their height along ``axis`` (:class:`OrientationProfile`).

    ``slabs`` is the number of slabs of equal thickness, or the heights that bound them. With a
    ``layer`` height the heights are folded on it, so that the layers of a stack add up: they
    then run from 0 to ``layer``, from the bottom of a layer at ``origin`` (by default that of the
    image). Heights are in the unit of the spacing of the image. ``reference`` is the axis of the
    image from which the angles are measured (by default the first of the two in the plane).

    Each particle weighs its volume, or 1 (``weights="number"``), times its weight against the
    frame (a particle cut by the faces of an image that is not periodic counts 0, one that could
    have been cut more than 1: :func:`morphogen.analysis.particle_sizes`). ``min_radius``: the
    smallest equivalent radius kept; ``min_elongation``: the particles whose shadow is rounder
    count in the fractions and the tensors, not in the angles. ``shapes``: those of the image
    already measured (:func:`morphogen.morphology.segmentation.particle_shapes`)."""
    src = as_image(image)
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError("axis: 0, 1 or 2")
    if weights not in ("volume", "number"):
        raise ValueError('weights: "volume" or "number"')
    plane = [a for a in range(3) if a != axis]
    reference = plane[0] if reference is None else int(reference)
    if reference not in plane:
        raise ValueError("reference: one of the two axes across that of the slabs")
    if shapes is None:
        shapes = particle_shapes(src, phase, separate=separate, min_radius=min_radius)
    if shapes.planar:
        raise ValueError("orientation_profile: a volume, not a section")

    h = float(src.spacing[axis])
    bottom = float(src.origin[axis])
    top = bottom + h * src.data.shape[axis]
    start = bottom if origin is None else float(origin)
    if layer is None:
        edges = _edges(slabs, bottom - start, top - start)
    else:
        if not float(layer) > 0:
            raise ValueError("layer: a positive height")
        edges = _edges(slabs, 0.0, float(layer))
    if np.diff(edges).min() < h * (1.0 - 1e-9):
        raise ValueError("slabs: none thinner than a voxel")
    count = len(edges) - 1

    def slab_of(heights) -> np.ndarray:
        z = np.asarray(heights, dtype=float) - start
        if layer is not None:
            z = np.mod(z, float(layer))
        else:
            z = np.clip(z, bottom - start, np.nextafter(top - start, -np.inf))
        found = np.searchsorted(edges, z, side="right") - 1
        return np.where((z >= edges[0]) & (z < edges[-1]), found, -1)

    # the phase, voxel by voxel
    planes = slab_of(bottom + h * (np.arange(src.data.shape[axis]) + 0.5))
    share = (src.data == phase).mean(axis=tuple(plane))
    fractions = np.array([share[planes == s].mean() if np.any(planes == s) else math.nan
                          for s in range(count)])  # fmt: skip

    # the particles
    w = shapes.weights * (shapes.radii**3 if weights == "volume" else 1.0)
    w = np.where(shapes.radii >= min_radius, w, 0.0)
    home = slab_of(shapes.centroids[:, axis])
    angle, ratio = shadow_angles(shapes, axis)
    if reference != plane[0]:
        angle = np.where(angle > 0, 90.0 - angle, -90.0 - angle)
    seen = np.where(ratio >= min_elongation, w, 0.0)
    tensors = np.full((count, 3, 3), math.nan)
    shares = np.full((count, len(ANGLE_CLASSES) - 1), math.nan)
    counts = np.zeros(count, dtype=np.int64)
    effective, means, orders, directions, p = (np.full(count, math.nan) for _ in range(5))
    for s in range(count):
        mine = (home == s) & (w > 0)
        counts[s] = np.count_nonzero(mine)
        if counts[s]:
            tensors[s] = orientation_tensors(shapes.axes[mine][:, :, 0], w[mine])[0]
        mine &= seen > 0
        if not mine.any():
            continue
        a, v = angle[mine], seen[mine]
        effective[s] = v.sum() ** 2 / np.sum(v**2)
        shares[s] = np.histogram(np.abs(a), ANGLE_CLASSES, weights=v)[0] / v.sum()
        means[s] = np.sum(v * np.abs(a)) / v.sum()
        z = _resultant(a, v)
        directions[s] = 0.5 * math.degrees(math.atan2(z.imag, z.real))
        orders[s], p[s] = planar_order(a, v, draws=draws, seed=seed)
    inside = home >= 0
    change = change_with_height(angle[inside], home[inside], seen[inside], draws=draws,
                                seed=seed)[1]  # fmt: skip
    return OrientationProfile(axis, edges, fractions, counts, effective, tensors, shares, means,
                              orders, directions, p, change)  # fmt: skip


__all__ = [
    "ANGLE_CLASSES",
    "OrientationProfile",
    "change_with_height",
    "orientation_profile",
    "planar_order",
    "shadow_angles",
]
