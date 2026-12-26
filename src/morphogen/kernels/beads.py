"""Printed beads: rounded rectangles swept along the segments of the paths of a layer
(Numba kernels).

A bead lies flat in its layer: at the distance ``a`` of a point from its path, measured in
the plane, and ``b`` from the middle of the layer, measured along the height, its signed
distance is that to the rectangle ``w x h`` with corners rounded by the radius ``r``::

    q = (a - (w / 2 - r), b - (h / 2 - r)),   f = |max(q, 0)| + min(max(q_1, q_2), 0) - r

exact outside: its ends are half discs of the width ``w`` seen from above. The segments are
registered in the uniform grid of cells of :mod:`morphogen.kernels.raster` as capsules that
hold them. At a point, the smallest distance of the beads of each phase ``p`` lowers
``depth[p - 1]``; the deepest bead of the lowest phase that holds the point gives its phase and
its label (the segment).

Two beads that touch may be bonded further than the flats of their sections, or less
(``bond_w``, ``bond_h``: the width of the bonds between the layers and the height of those
within a layer, for each bead). A bond (:func:`_bond`) is the place between two beads within
these lengths: it fills the gap beside their contact.

:func:`thin_gaps` finds the gaps between two beads thinner than the voxels they cross: the
cusps beside the height over which rounded beads touch, whose thin ends no sampling at the
centres of the voxels sees.

:func:`supports` lays paths one after the other on a map of the bed, and reads there what
each one rests on.

Loops over voxels are parallel over x-slices; each voxel is written by a single thread.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from morphogen.kernels.raster import _cell_of

#: Two beads nearer than this share of their size touch
TOUCH = 0.01
#: The width written for a joint without thickness, in diagonals of a voxel
JOINT = 1e-6


@njit(cache=True)
def _plan(x, y, s, start, end):
    """The distance of a point to the path of the bead ``s`` in the plane, and the unit vector
    from the path to it (zero on the path)."""
    ax, ay = start[s, 0], start[s, 1]
    dx, dy = end[s, 0] - ax, end[s, 1] - ay
    dd = dx * dx + dy * dy
    t = 0.0
    if dd > 0.0:
        t = min(max(((x - ax) * dx + (y - ay) * dy) / dd, 0.0), 1.0)
    px, py = x - (ax + t * dx), y - (ay + t * dy)
    a = math.hypot(px, py)
    if a > 0.0:
        return a, px / a, py / a
    return 0.0, 0.0, 0.0


@njit(cache=True)
def _bond(z, i, j, a, ux, uy, b, vx, vy, start, width, height, bond_w, bond_h):
    """The function of the bond of the beads ``i`` and ``j``, negative in it, of slope at most
    2; infinite when they do not touch. The point is at the distances ``a`` and ``b`` from
    their paths in the plane, along the unit vectors ``u`` and ``v``. Beads of one layer: the
    heights within ``bond_h``, between two paths that face each other half a width from each.
    Beads of two layers: the points above and below a width ``bond_w`` of both, from path to
    path."""
    zi, zj = start[i, 2], start[j, 2]
    mean = 0.5 * (height[i] + height[j])
    apart = abs(zi - zj)
    if apart > (1.0 + TOUCH) * mean:
        return np.inf
    if apart > 0.5 * mean:
        low, high = (i, j) if zi < zj else (j, i)
        face = 0.5 * (start[low, 2] + 0.5 * height[low] + start[high, 2] - 0.5 * height[high])
        beside = max(a - 0.5 * bond_w[i], b - 0.5 * bond_w[j])
        return max(beside, abs(z - face) - 0.5 * min(height[i], height[j]))
    if ux * vx + uy * vy > -0.2:  # on the same side of both, or across: no gap between them
        return np.inf
    above = abs(z - 0.5 * (zi + zj)) - 0.5 * min(bond_h[i], bond_h[j])
    return max(above, a + b - (1.0 + TOUCH) * 0.5 * (width[i] + width[j]))


@njit(cache=True)
def _side(x, y, z, s, start, end, width, height, corner):
    """The signed distance of a point to the bead ``s`` and its gradient, the outward normal
    of the nearest side."""
    ax, ay = start[s, 0], start[s, 1]
    dx, dy = end[s, 0] - ax, end[s, 1] - ay
    dd = dx * dx + dy * dy
    t = 0.0
    if dd > 0.0:
        t = min(max(((x - ax) * dx + (y - ay) * dy) / dd, 0.0), 1.0)
    px, py, pz = x - (ax + t * dx), y - (ay + t * dy), z - start[s, 2]
    a, b = math.hypot(px, py), abs(pz)
    ux, uy = (px / a, py / a) if a > 0.0 else (0.0, 0.0)
    uz = 1.0 if pz >= 0.0 else -1.0
    r = corner[s]
    q1, q2 = a - (0.5 * width[s] - r), b - (0.5 * height[s] - r)
    if q1 > 0.0 and q2 > 0.0:
        d = math.hypot(q1, q2)
        return d - r, ux * q1 / d, uy * q1 / d, uz * q2 / d
    if q1 > q2:
        return q1 - r, ux, uy, 0.0
    return q2 - r, 0.0, 0.0, uz


@njit(cache=True)
def _bonds(x, y, z, cell, offsets, items, start, end, width, height, corner, reach, phase, bond_w,
           bond_h, lower, depth, first, one_phase, second):  # fmt: skip
    """The least function of the bonds between the beads of a cell at a point, and the two
    beads (-1: none), among those that reach it. With ``lower``, each bond lowers ``depth``,
    that between beads of two phases for each phase up to the middle of the gap, outside the
    beads of the other phases (at ``first``, of the phase ``one_phase``, and ``second``)."""
    best, one, two = np.inf, -1, -1
    for m in range(offsets[cell], offsets[cell + 1]):
        i = items[m]
        if abs(z - start[i, 2]) > reach[i]:
            continue
        a, ux, uy = _plan(x, y, i, start, end)
        if a > reach[i]:
            continue
        for n in range(m + 1, offsets[cell + 1]):
            j = items[n]
            if abs(z - start[j, 2]) > reach[j]:
                continue
            b, vx, vy = _plan(x, y, j, start, end)
            if b > reach[j]:
                continue
            f = _bond(z, i, j, a, ux, uy, b, vx, vy, start, width, height, bond_w, bond_h)
            if f < best:
                best, one, two = f, i, j
            if lower and f < np.inf:
                p, q = phase[i] - 1, phase[j] - 1
                fp = max(f, -(second if phase[i] == one_phase else first))
                fq = max(f, -(second if phase[j] == one_phase else first))
                if p == q:
                    depth[p] = min(depth[p], fp)
                else:
                    fi = _side(x, y, z, i, start, end, width, height, corner)[0]
                    fj = _side(x, y, z, j, start, end, width, height, corner)[0]
                    half = 0.5 * (fi - fj)
                    depth[p] = min(depth[p], max(fp, half))
                    depth[q] = min(depth[q], max(fq, -half))
    return best, one, two


@njit(cache=True)
def _evaluate(x, y, z, cell, offsets, items, start, end, width, height, corner, reach, label,
              phase, bond_w, bond_h, inside, depth):  # fmt: skip
    """The beads at one point: ``depth[p - 1]`` lowered to the smallest signed distance of
    the beads of phase ``p``, and the distance, label and phase of the bead there: the deepest
    of the lowest phase that holds the point, or the nearest. A bond (when ``bond_w`` is not
    empty) belongs to the nearer of its two beads; those that cross a
    bead count for ``depth`` alone, when it is asked ``inside`` the beads."""
    best_f = np.inf
    first, one, second = np.inf, 0, np.inf  # the nearest phase and the next
    best_label = -1
    best_phase = 0
    for k in range(offsets[cell], offsets[cell + 1]):
        s = items[k]
        b = abs(z - start[s, 2])
        if b > reach[s]:
            continue
        ax, ay = start[s, 0], start[s, 1]
        dx, dy = end[s, 0] - ax, end[s, 1] - ay
        dd = dx * dx + dy * dy
        t = 0.0
        if dd > 0.0:
            t = min(max(((x - ax) * dx + (y - ay) * dy) / dd, 0.0), 1.0)
        px = x - (ax + t * dx)
        py = y - (ay + t * dy)
        a2 = px * px + py * py
        if a2 > reach[s] * reach[s]:
            continue
        r = corner[s]
        q1 = math.sqrt(a2) - (0.5 * width[s] - r)
        q2 = b - (0.5 * height[s] - r)
        f = math.hypot(max(q1, 0.0), max(q2, 0.0)) + min(max(q1, q2), 0.0) - r
        p = phase[s]
        if f < depth[p - 1]:
            depth[p - 1] = f
        if p == one:
            first = min(first, f)
        elif f < first:
            first, one, second = f, p, first
        elif f < second:
            second = f
        if p < best_phase if f <= 0.0 and best_f <= 0.0 and p != best_phase else f < best_f:
            best_f = f
            best_label = label[s]
            best_phase = p
    if bond_w.size and (inside or best_f > 0.0):
        g, i, j = _bonds(x, y, z, cell, offsets, items, start, end, width, height, corner, reach,
                         phase, bond_w, bond_h, inside, depth, first, one,
                         second)  # fmt: skip
        if best_f > 0.0 and g < best_f:
            fi = _side(x, y, z, i, start, end, width, height, corner)[0]
            fj = _side(x, y, z, j, start, end, width, height, corner)[0]
            near = i if fi <= fj else j
            best_f, best_label, best_phase = g, label[near], phase[near]
    return best_f, best_label, best_phase


@njit(parallel=True, cache=True)
def bead_points(offsets, items, start, end, width, height, corner, reach, label, phase, bond_w,
                bond_h, band, matrix_label, cell_lo, cell_h, cell_n, points, out_phase,
                out_label, out_depth):  # fmt: skip
    """The beads at points (rows of ``points``): the phase and the label of the bead that holds
    each point (0 and ``matrix_label`` outside them), and the smallest signed
    distance of the beads of each phase (``out_depth[p - 1]``, ``band`` beyond it)."""
    n_phases = out_depth.shape[0]
    for i in prange(points.shape[0]):
        depth = np.empty(n_phases)
        depth[:] = band
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
        f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, width, height, corner,
                              reach, label, phase, bond_w, bond_h, True, depth)  # fmt: skip
        for q in range(n_phases):
            out_depth[q, i] = depth[q]
        out_phase[i] = p if f <= 0.0 else 0
        out_label[i] = lab if f <= 0.0 else matrix_label


@njit(parallel=True, cache=True)
def bead_grid(offsets, items, start, end, width, height, corner, reach, label, phase, bond_w,
              bond_h, band, matrix_label, cell_lo, cell_h, cell_n, grid_lo, spacing, grid_shape,
              out_phase, out_label, out_depth):  # fmt: skip
    """The beads at the voxel centres of a grid: the phase (uint8) and the label (int32) of
    the bead that holds each, and the smallest signed distance of the beads of each phase
    (float32). The outputs of size 0 are not written."""
    n_phases = max(out_depth.shape[0], 1)
    for i in prange(grid_shape[0]):
        depth = np.empty(max(n_phases, 256))
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(grid_shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for k in range(grid_shape[2]):
                z = grid_lo[2] + (k + 0.5) * spacing[2]
                depth[:n_phases] = band
                cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
                f, lab, p = _evaluate(x, y, z, cell, offsets, items, start, end, width, height,
                                      corner, reach, label, phase, bond_w, bond_h,
                                      out_depth.size > 0, depth)  # fmt: skip
                if out_phase.size:
                    out_phase[i, j, k] = p if f <= 0.0 else 0
                if out_label.size:
                    out_label[i, j, k] = lab if f <= 0.0 else matrix_label
                if out_depth.size:
                    for q in range(n_phases):
                        out_depth[q, i, j, k] = depth[q]


@njit(cache=True)
def _facing(x, y, z, s, f, nx, ny, nz, gx, gy, gz, start, end, width, height, corner):
    """The side of the bead ``s`` that faces a surface of normal ``g``, seen from a point of the
    bead: its signed distance and normal, those of the nearest side (``f``, ``n``) or, where
    this one looks elsewhere, of the flat that does; infinite if there is none."""
    if nx * gx + ny * gy + nz * gz <= -0.2:
        return f, nx, ny, nz
    a, ux, uy = _plan(x, y, s, start, end)
    pz = z - start[s, 2]
    q1, q2 = a - 0.5 * width[s], abs(pz) - 0.5 * height[s]
    uz = 1.0 if pz >= 0.0 else -1.0
    if abs(gz) > 0.7:
        if uz * gz <= -0.2 and q1 <= -corner[s]:
            return q2, 0.0, 0.0, uz
    elif ux * gx + uy * gy <= -0.2 and q2 <= -corner[s]:
        return q1, ux, uy, 0.0
    return np.inf, 0.0, 0.0, 0.0


@njit(cache=True)
def _nearer(x, y, z, cell, offsets, items, own, g, gx, gy, gz, size, start, end, width, height,
            corner):  # fmt: skip
    """Whether another bead than ``own`` is nearer than ``g`` in the direction ``g``: the next
    segments of a path do not face a bead that its nearest one does."""
    for m in range(offsets[cell], offsets[cell + 1]):
        if items[m] != own:
            d, hx, hy, hz = _side(x, y, z, items[m], start, end, width, height, corner)
            if d < g - 1e-6 * size and hx * gx + hy * gy + hz * gz > 0.7:
                return True
    return False


@njit(parallel=True, cache=True)
def thin_gaps(offsets, items, start, end, width, height, corner, reach, label, phase, bond_w,
              bond_h, joints, cell_lo, cell_h, cell_n, grid_lo, spacing, grid_shape, out_gap,
              out_normal, out_edge):  # fmt: skip
    """The voxels that a gap between two beads crosses, thinner than they are along its normal:
    the width of the widest such gap in ``out_gap`` (0 elsewhere), its normal in
    ``out_normal``, and where a second gap of another direction crosses the voxel, the
    direction of the line where they meet in ``out_edge`` (zeros elsewhere).

    The middle of the gap, from the centre of the voxel (in a bead or in the gap itself)
    towards each bead that faces it, is outside all the beads, and the plane of the gap there
    crosses the voxel (a plane on a face counts for the voxel above): every voxel that it
    crosses counts, so that nothing holds across the gap by an edge or a corner.
    With ``joints``, also the joints of the beads in contact beyond their bond, open and without
    thickness (their width: ``JOINT`` of the voxel's diagonal)."""
    size = math.sqrt(spacing[0] ** 2 + spacing[1] ** 2 + spacing[2] ** 2)
    for i in prange(grid_shape[0]):
        depth = np.empty(256)
        x = grid_lo[0] + (i + 0.5) * spacing[0]
        for j in range(grid_shape[1]):
            y = grid_lo[1] + (j + 0.5) * spacing[1]
            for k in range(grid_shape[2]):
                out_gap[i, j, k] = 0.0
                out_edge[i, j, k, :] = 0.0
                z = grid_lo[2] + (k + 0.5) * spacing[2]
                cell = _cell_of(x, y, z, cell_lo, cell_h, cell_n)
                own, f = -1, np.inf
                nx = ny = nz = 0.0
                for m in range(offsets[cell], offsets[cell + 1]):
                    g, gx, gy, gz = _side(x, y, z, items[m], start, end, width, height, corner)
                    if g < f:
                        own, f, nx, ny, nz = items[m], g, gx, gy, gz
                if own < 0 or f > 0.5 * size:
                    continue
                for m in range(offsets[cell], offsets[cell + 1]):
                    s = items[m]
                    if s == own:
                        continue
                    g, gx, gy, gz = _side(x, y, z, s, start, end, width, height, corner)
                    if g > 1.5 * size:
                        continue
                    e, ox, oy, oz = _facing(x, y, z, own, f, nx, ny, nz, gx, gy, gz, start, end,
                                            width, height, corner)  # fmt: skip
                    contact = e + g <= 1e-6 * size
                    if e == np.inf or (contact and not joints):
                        continue
                    step = 0.5 * (g - e)  # to the middle of the gap, along the normal
                    # the plane of the gap, its greatest component positive
                    px, py, pz = ox - gx, oy - gy, oz - gz
                    norm = math.sqrt(px * px + py * py + pz * pz)
                    most = max(abs(px), abs(py), abs(pz))
                    if px == -most or py == -most or pz == -most:
                        norm = -norm
                    px, py, pz = px / norm, py / norm, pz / norm
                    far = step * (ox * px + oy * py + oz * pz)
                    half = 0.5 * (abs(px) * spacing[0] + abs(py) * spacing[1]
                                  + abs(pz) * spacing[2])  # fmt: skip
                    within = -half <= far + 1e-6 * half < half
                    if e > 0.0:  # a centre in the gap: a voxel of void if the gap is wider
                        within = within and e + g < 2.0 * half
                    if not within or _nearer(x, y, z, cell, offsets, items, own, g, gx, gy, gz,
                                             size, start, end, width, height, corner):  # fmt: skip
                        continue
                    mx, my, mz = x + step * ox, y + step * oy, z + step * oz
                    there = _cell_of(mx, my, mz, cell_lo, cell_h, cell_n)
                    if contact:
                        if _bonds(mx, my, mz, there, offsets, items, start, end, width, height,
                                  corner, reach, phase, bond_w, bond_h, False, depth, 0.0, 0,
                                  0.0)[0] <= 0.0:  # fmt: skip
                            continue
                        # beads side by side, not the segments of a path or paths that cross
                        beside = abs(oz) < 0.5
                        covered = beside and e + g < -0.5 * min(width[own], width[s])
                        for t in range(offsets[there], offsets[there + 1]):
                            q = items[t]
                            if q != own and q != s and not covered:  # by a third bead
                                if beside:
                                    c = _plan(mx, my, q, start, end)[0] - 0.5 * width[q]
                                    if abs(mz - start[q, 2]) >= 0.5 * height[q]:
                                        c = np.inf
                                else:
                                    c = _side(mx, my, mz, q, start, end, width, height, corner)[0]
                                covered = c < 0.5 * (e + g) - 1e-6 * size
                        if covered:
                            continue
                    else:
                        depth[:] = np.inf
                        if _evaluate(mx, my, mz, there, offsets, items, start, end, width, height,
                                     corner, reach, label, phase, bond_w, bond_h, False,
                                     depth)[0] <= 0.0:  # fmt: skip
                            continue
                    wide = JOINT * size if contact else e + g
                    before = out_gap[i, j, k]
                    if before > 0.0:
                        qx, qy, qz = out_normal[i, j, k]
                        if abs(px * qx + py * qy + pz * qz) < 0.7:  # another direction
                            cx, cy, cz = py * qz - pz * qy, pz * qx - px * qz, px * qy - py * qx
                            norm = math.sqrt(cx * cx + cy * cy + cz * cz)
                            out_edge[i, j, k, 0] = cx / norm
                            out_edge[i, j, k, 1] = cy / norm
                            out_edge[i, j, k, 2] = cz / norm
                    if wide > before:
                        out_gap[i, j, k] = wide
                        out_normal[i, j, k, 0] = px
                        out_normal[i, j, k, 1] = py
                        out_normal[i, j, k, 2] = pz


@njit(cache=True)
def supports(start, end, offsets, top, radius, least, shares, lower, pixel, shape):
    """What each path rests on, the paths laid in turn on a map of the bed (its pixels
    ``pixel`` wide): for each of the ``shares`` of its length, the greatest height ``t <= top[p]
    - least[p]`` that this share lies on or above, 0 for the bed. The path ``p`` has the
    segments ``offsets[p]`` to ``offsets[p + 1]``, its top at ``top[p]``, and covers the pixels
    within ``radius[p]``. Each pixel keeps the last two tops laid on it that differ by more than
    ``least``, so that the beads of the same layer, or the turn of a spiral just laid, do not
    hide what is below."""
    over, under = np.zeros((shape[0], shape[1])), np.zeros((shape[0], shape[1]))
    out = np.zeros((len(top), len(shares)))
    for p in range(len(top)):
        z, thin = top[p], least[p]
        count = 0
        for s in range(offsets[p], offsets[p + 1]):
            length = math.hypot(end[s, 0] - start[s, 0], end[s, 1] - start[s, 1])
            count += max(1, math.ceil(length / pixel))
        if count == 0:
            continue
        cells, below = np.empty((count, 2), dtype=np.int64), np.empty(count)
        m = 0
        for s in range(offsets[p], offsets[p + 1]):
            dx, dy = end[s, 0] - start[s, 0], end[s, 1] - start[s, 1]
            n = max(1, math.ceil(math.hypot(dx, dy) / pixel))
            for k in range(n):
                t = (k + 0.5) / n
                i = min(max(int((start[s, 0] + t * dx - lower[0]) / pixel), 0), shape[0] - 1)
                j = min(max(int((start[s, 1] + t * dy - lower[1]) / pixel), 0), shape[1] - 1)
                cells[m, 0], cells[m, 1] = i, j
                below[m] = 0.0
                if over[i, j] <= z - thin:
                    below[m] = over[i, j]
                elif under[i, j] <= z - thin:
                    below[m] = under[i, j]
                m += 1
        below = np.sort(below)
        for k in range(len(shares)):
            out[p, k] = below[count - max(1, math.ceil(shares[k] * count))]
        around = int(radius[p] / pixel)
        for m in range(count):
            for i in range(max(cells[m, 0] - around, 0), min(cells[m, 0] + around + 1, shape[0])):
                for j in range(max(cells[m, 1] - around, 0),
                               min(cells[m, 1] + around + 1, shape[1])):  # fmt: skip
                    far = math.hypot(i - cells[m, 0], j - cells[m, 1])
                    if far * pixel > radius[p]:
                        continue
                    if z > over[i, j] + thin:
                        under[i, j], over[i, j] = over[i, j], z
                    elif z > over[i, j]:
                        over[i, j] = z
                    elif under[i, j] < z < over[i, j] - thin:
                        under[i, j] = z
    return out
