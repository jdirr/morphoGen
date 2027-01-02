"""The elasticity of Penrose's rhombi as springs: the moduli of Rieger & Danescu (arXiv
2612.48062) found again on periodic approximants, and the closed form of their limit of
stiff corners (theory notes §470).

**The model.** The vertices of a tiling by rhombi of edge ``a`` are joined by two kinds of
springs: along each edge, of stiffness ``k1`` (``stretch``), and at each corner of each tile,
of stiffness ``k2`` (``corner``). For the corner at ``i`` between the unit edges ``n`` towards
``j`` and ``m`` towards ``k``, with ``v = u_j - u_i`` and ``w = u_k - u_i``, its energy is, by
the law of :data:`CORNERS`:

* ``"keating"``: ``k2 / 2 (v . m + w . n)^2``, the three-body springs of Kirkwood and Keating
  (their eq. 6), which mix the changes of angle with those of length;
* ``"angular"``: ``k2 / 2 (a dθ / θ)^2``, the change ``dθ`` of the angle alone, relative to the
  angle ``θ`` (their eq. 9);
* ``"joint"``: ``k2 / 2 (a dθ)^2``, the same for all angles, as an elastic weld.

**What it tests.** :func:`spring_stiffness` solves the springs of any periodic planar framework,
the corners being the pairs of neighbouring edges around each node; :func:`penrose_moduli`
those of a periodic approximant of a tiling, :func:`disk_moduli` those of a disk of tiles
around the centre of fivefold symmetry of the star or of the sun whose border follows the mean
strain, as in the paper. :data:`PAPER` holds the limits that the paper prints for ``k1 = 1``,
``k2 = 0.1``, and :func:`compare` sets both side by side.

**The closed form** (:func:`stiff_corners`). When the corners are much stiffer than the edges, in
changes of angle alone, the edges keep their directions: each ribbon of rhombi that share the
direction of an edge widens by one amount, and the moduli are ``λ = -k1 / 2A``, ``μ = k1 / A``,
``A`` the mean area of a tile over ``a²``, for any tiling whose edges share out equally among
three or more directions equally spaced (the five of Penrose, the four of Ammann and Beenker): a
Poisson's ratio of ``-1/3``. With no edge springs at all, that same motion is free, and both
moduli vanish in the infinite tiling; a disk of ``R`` edges whose border is held keeps ``μ``
of order ``1 / R``, and a ratio of ``-1``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from morphogen.design.frames import Framework
from morphogen.domain import Domain
from morphogen.models.aperiodic import AperiodicTiling, mean_tile

#: The laws of the springs at the corners of the tiles.
CORNERS = ("keating", "angular", "joint")
#: The Lamé moduli ``(λ, μ)`` of the infinite tiling printed by Rieger & Danescu (the limits of
#: their Figure 6) for edges of stiffness 1 and corners of stiffness 0.1, by law of corners.
PAPER = {"keating": (0.1949, 0.4105), "angular": (0.2573, 0.2951)}
#: The lowest Poisson's ratio that they find below ``atan(k2 / k1) = 90`` degrees, and the angle
#: (degrees) where they find it, on a grid of 3 degrees (their Figure 7 and its text).
LOWEST = {"keating": (-0.21, 48.0), "angular": (-0.33, 87.0)}


def lame(stiffness) -> tuple[float, float]:
    """The Lamé moduli ``(λ, μ)`` of the isotropic stiffness of the plane nearest to a given
    one (3 x 3: 11, 22, 12, engineering shear)."""
    c = np.asarray(stiffness, dtype=float)
    bulk = (c[0, 0] + c[1, 1] + 2.0 * c[0, 1]) / 4.0
    shear = (c[0, 0] + c[1, 1] - 2.0 * c[0, 1] + 4.0 * c[2, 2]) / 8.0
    return float(bulk - shear), float(shear)


def poisson(lam: float, mu: float) -> float:
    """The Poisson's ratio ``λ / (λ + 2μ)`` of an isotropic plane."""
    return lam / (lam + 2.0 * mu)


def corners(framework: Framework) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The corners of the tiles of a planar framework: around each node, its edges by
    increasing angle, each with the next. Returns the two bars of each corner and whether each
    of them starts there (or ends), and the angle of the corner (radians)."""
    v = framework.vectors()[:, :2]
    count = framework.n_bars
    node = np.concatenate([framework.bars[:, 0], framework.bars[:, 1]])
    bar = np.tile(np.arange(count), 2)
    starts = np.repeat([True, False], count)
    out = np.where(starts[:, None], v[bar], -v[bar])
    angle = np.arctan2(out[:, 1], out[:, 0])
    order = np.lexsort((angle, node))
    node, bar, starts, angle = node[order], bar[order], starts[order], angle[order]
    first = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    after = np.arange(len(node)) + 1
    after[np.r_[first[1:], len(node)] - 1] = first  # the last edge of a node, then its first
    opening = np.mod(angle[after] - angle, 2.0 * np.pi)
    return np.column_stack([bar, bar[after]]), np.column_stack([starts, starts[after]]), opening


def _springs(framework: Framework, stretch: float, corner: float, law: str, kept=None):
    """The elongations of the springs (edges, then corners) for the displacements of the nodes
    (a sparse matrix) and for the three unit strains, and their stiffnesses. ``kept``: the
    corners to take, and the edges that they use."""
    if law not in CORNERS:
        raise ValueError(f"law: one of {CORNERS}")
    d = framework.vectors()[:, :2]
    length = np.linalg.norm(d, axis=1)
    n = d / length[:, None]
    pairs, starts, opening = corners(framework)
    edges = np.arange(framework.n_bars)
    if kept is not None:
        pairs, starts, opening = pairs[kept], starts[kept], opening[kept]
        edges = np.unique(pairs)
    sign = np.where(starts, 1.0, -1.0)
    m1, m2 = (sign[:, k, None] * n[pairs[:, k]] for k in (0, 1))  # away from the corner
    if law == "keating":
        g1, g2, weight = m2, m1, np.full(len(pairs), float(corner))
    else:  # a dθ = -(the change of the cosine) a / sin θ
        cos = np.cos(opening)[:, None]
        g1, g2 = m2 - cos * m1, m1 - cos * m2
        weight = corner / np.sin(opening) ** 2
        if law == "angular":
            weight = weight / opening**2
    # the elongations as sums of g . (u_end - u_start) over the bars
    m, c = len(edges), len(pairs)
    row = np.concatenate([np.arange(m), m + np.arange(c), m + np.arange(c)])
    bar = np.concatenate([edges, pairs[:, 0], pairs[:, 1]])
    g = np.concatenate([n[edges], sign[:, 0, None] * g1, sign[:, 1, None] * g2])
    p, q = framework.bars[bar, 0], framework.bars[bar, 1]
    rows = np.repeat(row, 4)
    cols = np.stack([2 * p, 2 * p + 1, 2 * q, 2 * q + 1], axis=1).ravel()
    gradient = sp.csr_matrix(
        (np.concatenate([-g, g], axis=1).ravel(), (rows, cols)),
        shape=(m + c, 2 * framework.n_nodes),
    )
    mean = np.zeros((m + c, 3))
    np.add.at(mean, row, np.column_stack([
        g[:, 0] * d[bar, 0], g[:, 1] * d[bar, 1],
        0.5 * (g[:, 0] * d[bar, 1] + g[:, 1] * d[bar, 0]),
    ]))  # fmt: skip
    return gradient, mean, np.concatenate([np.full(m, float(stretch)), weight])


def _solved(gradient, mean, weight, free, area: float) -> np.ndarray:
    """The stiffness (3 x 3) of springs whose ``free`` unknowns relax."""
    from morphogen.homogenization.solvers import LinearSolver

    b = gradient[:, free]
    w = sp.diags(weight)
    solver = LinearSolver((b.T @ w @ b).tocsr(), method="direct")
    load = -(b.T @ (weight[:, None] * mean))
    u = np.stack([solver.solve(load[:, k])[0] for k in range(3)], axis=1)
    e = mean + b @ u
    return e.T @ (weight[:, None] * e) / area


def spring_stiffness(
    framework: Framework, stretch: float = 1.0, corner: float = 0.1, law: str = "keating"
) -> np.ndarray:
    """The macroscopic stiffness (3 x 3: 11, 22, 12, engineering shear) of the springs of a
    periodic planar framework, in one piece: ``stretch`` along its edges, ``corner`` at the
    corners of its tiles, of a ``law`` of :data:`CORNERS`."""
    gradient, mean, weight = _springs(framework, stretch, corner, law)
    free = np.arange(2, 2 * framework.n_nodes)  # the translations
    return _solved(gradient, mean, weight, free, float(np.prod(framework.box[:2])))


def penrose_moduli(
    order: int = 7, stretch: float = 1.0, corner: float = 0.1, law: str = "keating", *,
    tiling: str = "penrose", periods: int = 1, seed: int = 0,
) -> tuple[float, float]:  # fmt: skip
    """The Lamé moduli ``(λ, μ)`` of the springs of a periodic approximant of a tiling by
    rhombi (``periods`` of it along each axis), of unit edges."""
    model = AperiodicTiling(tiling=tiling, edge=1.0, radius=0.01, approximant=order)
    p = periods * model.period()[:2]
    domain = Domain(size=(p[0], p[1], 1.0))
    framework = model.framework(domain, np.random.default_rng(seed))[0]
    return lame(spring_stiffness(framework, stretch, corner, law))


def disk_moduli(
    radius: float, stretch: float = 1.0, corner: float = 0.1, law: str = "keating",
    *, pattern: str = "star",
) -> tuple[float, float]:  # fmt: skip
    """The Lamé moduli of the springs of the rhombi whose centres are within ``radius`` edges of
    the centre of the star or of the sun of Penrose, the vertices of the border following
    the mean strain: the boundary conditions of the paper, whose moduli bound those of the
    infinite tiling from above and, by symmetry, are isotropic."""
    model = AperiodicTiling(tiling="penrose", edge=1.0, radius=0.01, pattern=pattern)
    size = 2.0 * (radius + 4.0)
    domain = Domain(size=(size, size, 1.0), periodic=False)
    framework, origin, _ = model.framework(domain, np.random.default_rng(0))
    middle = 0.5 * (np.asarray(domain.lower) + np.asarray(domain.upper)) - np.asarray(origin)
    pairs, starts, opening = corners(framework)
    v = framework.vectors()[:, :2]
    ends = framework.bars[pairs, np.where(starts, 0, 1)][:, 0]
    sides = np.where(starts[:, :, None], v[pairs], -v[pairs])
    centres = framework.nodes[ends, :2] + 0.5 * sides.sum(axis=1)
    kept = np.linalg.norm(centres - middle[:2], axis=1) < radius
    n = framework.n_nodes
    inside = np.bincount(ends[kept], minlength=n)
    inner = (inside > 0) & (inside == np.bincount(ends, minlength=n))
    gradient, mean, weight = _springs(framework, stretch, corner, law, kept)
    free = np.flatnonzero(np.repeat(inner, 2))
    area = 0.25 * float(np.sin(opening[kept]).sum())  # four corners in each rhombus
    return lame(_solved(gradient, mean, weight, free, area))


def stiff_corners(tiling: str = "penrose", stretch: float = 1.0) -> dict[str, float]:
    """The moduli of a tiling by rhombi whose corners keep their angles (the limit of ``corner``
    infinite with the laws ``"angular"`` and ``"joint"``): ``lambda``, ``mu``, ``young`` and
    ``poisson``, which is ``-1/3``."""
    k = stretch / mean_tile(tiling)
    lam, mu = -0.5 * k, k
    nu = poisson(lam, mu)
    return {"lambda": lam, "mu": mu, "young": 2.0 * mu * (1.0 + nu), "poisson": nu}


def compare(order: int = 9) -> dict[str, dict[str, tuple[float, float]]]:
    """The Lamé moduli of the paper (:data:`PAPER`) and those of an approximant, by law of
    the corners."""
    return {law: {"paper": PAPER[law], "computed": penrose_moduli(order, law=law)}
            for law in PAPER}  # fmt: skip


def lowest_poisson(law: str = "angular", order: int = 6, step: float = 3.0) -> tuple[float, float]:
    """The lowest Poisson's ratio for ``(k1, k2) = (cos t, sin t)``, ``t`` every ``step`` degrees
    below 90, and that angle, on an approximant: the scan of the paper's Figure 7."""
    angles = np.arange(step, 90.0, step)
    found = [
        poisson(*penrose_moduli(order, math.cos(t), math.sin(t), law)) for t in np.radians(angles)
    ]
    k = int(np.argmin(found))
    return float(found[k]), float(angles[k])
