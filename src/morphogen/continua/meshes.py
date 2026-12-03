"""Meshes of the benchmarks of generalized continua: a quarter of a square plate with a
circular hole, its six-node elements curved along the hole (exact circle at their middle
nodes), graded towards the hole where the stresses and the microrotations vary on the
material lengths."""

from __future__ import annotations

import numpy as np

from morphogen.mesh.triangles import TriMesh


def plate_with_hole(radius: float, width: float, *, radial: int = 24, angular: int = 24,
                    grading: float = 1.15, order: int = 2) -> TriMesh:  # fmt: skip
    """The quarter ``x, y >= 0`` of the square plate ``|x|, |y| <= width`` with a hole of
    ``radius`` at its centre: ``radial`` layers of elements from the hole to the sides
    (each ``grading`` times thicker than the one before), ``angular`` along the quarter
    circle (an even number), two triangles per quadrilateral; six-node elements with the
    middle nodes of the hole on the circle."""
    if angular % 2:
        raise ValueError("angular: an even number (a node on the diagonal)")
    theta = np.linspace(0.0, 0.5 * np.pi, angular + 1)
    # the outer points on the sides x = width (theta < pi/4) and y = width
    right = np.column_stack([np.full_like(theta, width), width * np.tan(theta)])
    top = np.column_stack([width / np.maximum(np.tan(theta), 1e-300), np.full_like(theta, width)])
    outer = np.where(theta[:, None] <= 0.25 * np.pi + 1e-12, right, top)
    outer[-1] = (0.0, width)
    inner = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    steps = grading ** np.arange(radial)
    xi = np.concatenate([[0.0], np.cumsum(steps) / steps.sum()])
    nodes = inner[None, :, :] * (1 - xi)[:, None, None] + outer[None, :, :] * xi[:, None, None]
    n_t = angular + 1
    nodes = nodes.reshape(-1, 2)
    nodes[np.abs(nodes) < 1e-14 * width] = 0.0
    tri = []
    for i in range(radial):
        for j in range(angular):
            a, b = i * n_t + j, i * n_t + j + 1
            c, d = (i + 1) * n_t + j, (i + 1) * n_t + j + 1
            tri += [(a, c, d), (a, d, b)] if (i + j) % 2 == 0 else [(a, c, b), (b, c, d)]
    tri = np.array(tri, dtype=np.int64)
    # counterclockwise
    p = nodes[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (
        p[:, 1, 1] - p[:, 0, 1]
    )
    tri[area < 0] = tri[area < 0][:, [0, 2, 1]]
    mesh = TriMesh(nodes, tri, np.zeros(len(tri), dtype=np.int64), (0.0, 0.0), (width, width),
                   periodic=False, metadata={"mesher": "plate_with_hole"})  # fmt: skip
    if order == 1:
        return mesh
    mesh = mesh.quadratic()
    x = mesh.nodes
    r = np.linalg.norm(x, axis=1)
    el = mesh.elements
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        on = (np.abs(r[el[:, a]] - radius) < 1e-9 * radius) & (
            np.abs(r[el[:, b]] - radius) < 1e-9 * radius
        )
        mid = el[on, 3 + k]
        x[mid] *= (radius / np.linalg.norm(x[mid], axis=1))[:, None]
    return mesh


def disk_mesh(radius: float, rings: int = 8, *, order: int = 2) -> TriMesh:
    """A disc of ``radius`` centred at the origin: ``rings`` rings of nodes (``6 k`` on the
    ring ``k``) joined by triangles, six-node elements with the middle nodes of the rim on
    the circle (the box: the square ``[-radius, radius]²``)."""
    nodes = [np.zeros(2)]
    start = [0]
    for k in range(1, rings + 1):
        start.append(len(nodes))
        theta = 2 * np.pi * np.arange(6 * k) / (6 * k)
        nodes.extend(radius * k / rings * np.column_stack([np.cos(theta), np.sin(theta)]))
    nodes = np.array(nodes)
    tri = []
    for k in range(1, rings + 1):
        inner = [0] if k == 1 else list(range(start[k - 1], start[k - 1] + 6 * (k - 1)))
        outer = list(range(start[k], start[k] + 6 * k))
        # walk the six sectors: k outer edges and k - 1 inner edges each
        for s in range(6):
            for j in range(k):
                o0 = outer[(s * k + j) % (6 * k)]
                o1 = outer[(s * k + j + 1) % (6 * k)]
                i0 = inner[(s * (k - 1) + j) % max(len(inner), 1)] if k > 1 else 0
                tri.append((i0, o0, o1))
                if j < k - 1:
                    i1 = inner[(s * (k - 1) + j + 1) % len(inner)]
                    tri.append((i0, o1, i1))
    tri = np.array(tri, dtype=np.int64)
    p = nodes[tri]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (
        p[:, 1, 1] - p[:, 0, 1]
    )
    tri[area < 0] = tri[area < 0][:, [0, 2, 1]]
    mesh = TriMesh(nodes, tri, np.zeros(len(tri), dtype=np.int64), (-radius, -radius),
                   (radius, radius), periodic=False, metadata={"mesher": "disk"})  # fmt: skip
    if order == 1:
        return mesh
    mesh = mesh.quadratic()
    x = mesh.nodes
    r = np.linalg.norm(x, axis=1)
    el = mesh.elements
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        on = (np.abs(r[el[:, a]] - radius) < 1e-9 * radius) & (
            np.abs(r[el[:, b]] - radius) < 1e-9 * radius
        )
        mid = el[on, 3 + k]
        x[mid] *= (radius / np.linalg.norm(x[mid], axis=1))[:, None]
    return mesh


def tensor_mesh(xs, ys, phase=None, *, order: int = 2, periodic: bool = True) -> TriMesh:
    """The rectangle cut by the lines ``x = xs`` and ``y = ys`` (increasing coordinates,
    the first and last its sides) into rectangles of two triangles each, its opposite sides
    matching: cells whose phases follow the lines (layers, square inclusions). ``phase``:
    a function of the centroids (k, 2) of the triangles returning their phases (0 by
    default)."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel()])
    ny = len(ys)
    tri = []
    for i in range(len(xs) - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            tri += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    tri = np.array(tri, dtype=np.int64)
    centroids = nodes[tri].mean(axis=1)
    phases = (np.zeros(len(tri), dtype=np.int64) if phase is None
              else np.asarray(phase(centroids), dtype=np.int64))  # fmt: skip
    mesh = TriMesh(nodes, tri, phases, (xs[0], ys[0]), (xs[-1], ys[-1]), periodic=periodic,
                   metadata={"mesher": "tensor"})  # fmt: skip
    return mesh.quadratic() if order == 2 else mesh


def graded(a: float, b: float, n: int, ratio: float = 1.0) -> np.ndarray:
    """``n + 1`` coordinates from ``a`` to ``b``, each interval ``ratio`` times the one
    before (``ratio < 1``: refined towards ``b``)."""
    steps = ratio ** np.arange(n)
    return a + (b - a) * np.concatenate([[0.0], np.cumsum(steps) / steps.sum()])


__all__ = ["disk_mesh", "graded", "plate_with_hole", "tensor_mesh"]
