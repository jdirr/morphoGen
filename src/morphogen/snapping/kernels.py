"""Kernels of the soft sheets (Numba): the forces and the tangent of the rubber on
quadratic triangles, and those of the edges that touch one another or a rigid rod.

The energy of the rubber depends on the in-plane deformation gradient ``F`` by ``I = F:F``
and ``J = det F`` (and on the stretch ``l`` across the thickness): its derivatives
``psi_I, psi_J, psi_JJ, psi_IJ`` give the first Piola-Kirchhoff stress ``P = 2 psi_I F +
psi_J cof F`` and its tangent (theory notes, §422).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

#: The states of the sheet across its thickness: in plane stress (incompressible), in
#: plane strain, and in generalized plane strain (one stretch for the whole sheet)
STRESS, STRAIN, GENERALIZED = 0, 1, 2


@njit(cache=True, inline="always", error_model="numpy")
def _law(kind, mu, bulk, i1, jac, lam):
    """The energy density and its derivatives in ``I``, ``J`` and the stretch ``l`` across
    the thickness: ``psi, psi_I, psi_J, psi_IJ, psi_JJ, psi_l, psi_Il, psi_Jl, psi_ll``."""
    if kind == STRESS:
        j2 = 1.0 / (jac * jac)
        return (0.5 * mu * (i1 + j2 - 3.0), 0.5 * mu, -mu * j2 / jac, 0.0, 3.0 * mu * j2 * j2,
                0.0, 0.0, 0.0, 0.0)  # fmt: skip
    j3 = jac * lam
    a = j3 ** (-2.0 / 3.0)
    t = i1 + lam * lam
    psi = 0.5 * mu * (a * t - 3.0) + 0.5 * bulk * (j3 - 1.0) ** 2
    # in the volume ratio j3 at fixed trace, then by the chain rule
    d1 = -mu * a * t / (3.0 * j3) + bulk * (j3 - 1.0)
    d2 = 5.0 * mu * a * t / (9.0 * j3 * j3) + bulk
    di = 0.5 * mu * a
    dit = -mu * a / (3.0 * j3)
    p_l = d1 * jac + mu * a * lam
    p_il = dit * jac
    p_jl = d2 * jac * lam + d1 + 2.0 * lam * dit * lam
    p_ll = d2 * jac * jac + 4.0 * lam * dit * jac + mu * a
    return psi, di, d1 * lam, dit * lam, d2 * lam * lam, p_l, p_il, p_jl, p_ll


@njit(cache=True, error_model="numpy")
def rubber_forces(x, tri, grads, weights, kind, mu, bulk, lam, tangent, slot, scale, data, f,
                  across, across_k):  # fmt: skip
    """The energy of the sheet at the positions-displacements ``x`` (``2 n``: along x, then
    along y), its forces added to ``f`` and, with ``tangent``, its tangent added to the
    entries ``data`` of the reduced matrix: ``slot[e, 144]`` the entry of each pair of the
    twelve degrees of freedom of the triangle ``e`` (-1: none), ``scale[e, 12]`` the weight
    of each. ``across`` (size ``2 n + 1``) receives the derivative of ``f`` in the stretch
    ``l`` and, last, ``dU/dl``; ``across_k[0]`` the second derivative in ``l``. Returns the
    energy (``inf`` where a triangle is inverted)."""
    n = len(x) // 2
    m, nq = weights.shape
    energy = 0.0
    dofs = np.empty(12, np.int64)
    u = np.empty((2, 6))
    fe = np.empty(12)
    ge = np.empty(12)
    ke = np.empty((12, 12))
    b1, b2 = np.empty(12), np.empty(12)
    for e in range(m):
        for a in range(6):
            node = tri[e, a]
            dofs[a], dofs[6 + a] = node, n + node
            u[0, a], u[1, a] = x[node], x[n + node]
        fe[:] = 0.0
        ge[:] = 0.0
        ke[:, :] = 0.0
        for q in range(nq):
            g = grads[e, q]
            f00, f01, f10, f11 = 1.0, 0.0, 0.0, 1.0
            for a in range(6):
                f00 += u[0, a] * g[a, 0]
                f01 += u[0, a] * g[a, 1]
                f10 += u[1, a] * g[a, 0]
                f11 += u[1, a] * g[a, 1]
            jac = f00 * f11 - f01 * f10
            if not jac > 0.0:
                return math.inf
            i1 = f00 * f00 + f01 * f01 + f10 * f10 + f11 * f11
            psi, p_i, p_j, p_ij, p_jj, p_l, p_il, p_jl, p_ll = _law(kind, mu, bulk, i1, jac, lam)
            w = weights[e, q]
            energy += w * psi
            # the cofactor and the virtual changes of I/2 (b1) and of J (b2)
            for a in range(6):
                gx, gy = g[a, 0], g[a, 1]
                b1[a] = f00 * gx + f01 * gy
                b1[6 + a] = f10 * gx + f11 * gy
                b2[a] = f11 * gx - f10 * gy
                b2[6 + a] = -f01 * gx + f00 * gy
            for a in range(12):
                fe[a] += w * (2.0 * p_i * b1[a] + p_j * b2[a])
            if kind == GENERALIZED:
                across[2 * n] += w * p_l
                across_k[0] += w * p_ll
                for a in range(12):
                    ge[a] += w * (2.0 * p_il * b1[a] + p_jl * b2[a])
            if tangent:
                for a in range(12):
                    c1 = w * 2.0 * p_ij * b2[a]
                    c2 = w * (2.0 * p_ij * b1[a] + p_jj * b2[a])
                    for b in range(a, 12):
                        ke[a, b] += c1 * b1[b] + c2 * b2[b]
                for a in range(6):
                    for b in range(6):
                        gab = 2.0 * p_i * w * (g[a, 0] * g[b, 0] + g[a, 1] * g[b, 1])
                        if b >= a:
                            ke[a, b] += gab
                            ke[6 + a, 6 + b] += gab
                        ke[a, 6 + b] += p_j * w * (g[a, 0] * g[b, 1] - g[a, 1] * g[b, 0])
        for a in range(12):
            f[dofs[a]] += fe[a]
        if kind == GENERALIZED:
            for a in range(12):
                across[dofs[a]] += ge[a]
        if tangent:
            for a in range(12):
                sa = scale[e, a]
                for b in range(12):
                    k = slot[e, 12 * a + b]
                    if k >= 0:
                        data[k] += sa * scale[e, b] * (ke[a, b] if b >= a else ke[b, a])
    return energy


# -- edges that touch ------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _press(d, skin, smooth, stiff):
    """The energy per unit length of two edges at the distance ``d``, its derivative and its
    second derivative: none beyond the ``skin``, a stiffness ``stiff`` within it, reached
    smoothly over ``smooth``."""
    c = skin - d
    if c <= 0.0:
        return 0.0, 0.0, 0.0
    if c < smooth:
        return stiff * c**3 / (6.0 * smooth), -stiff * c * c / (2.0 * smooth), stiff * c / smooth
    return (stiff * (0.5 * c * c - 0.5 * smooth * c + smooth * smooth / 6.0),
            -stiff * (c - 0.5 * smooth), stiff)  # fmt: skip


#: The number of consecutive segments of a ring in a box of the search
BOX = 8

#: The places of a segment where its contact is integrated and their shares of its length: the
#: rule of Gauss and Lobatto, whose ends are the corners of the edge. Two edges made of straight
#: segments start to cross where a corner of one goes through a segment of the other: a rule
#: without the corners would let a crease through between its places.
PLACES = (0.0, 0.5 - 0.5 / math.sqrt(5.0), 0.5 + 0.5 / math.sqrt(5.0), 1.0)
SHARES = (1.0 / 12.0, 5.0 / 12.0, 5.0 / 12.0, 1.0 / 12.0)


@njit(cache=True, inline="always")
def _seen(arc, first, n, i, j, sq, total, apart):
    """Whether the segment ``j`` of a ring is seen from a place of its segment ``i`` at the
    distance ``sq`` along it: neither this segment nor one next to it, and at least ``apart``
    from the place along the ring at rest."""
    gap = abs(i - j)
    if gap <= 1 or gap == n - 1:
        return False
    lo, hi = arc[first + j], arc[first + j + 1]
    d1, d2 = abs(lo - sq), abs(hi - sq)
    return min(min(d1, total - d1), min(d2, total - d2)) >= apart


@njit(cache=True)
def facing_pairs(x, y, ring, start, arc, skin, apart, near):
    """The pairs of points of the edges and of segments (kind 0) or corners (kind 1) of the
    same ring of edges closer than ``skin``: rows ``(ring, segment of the point, which of
    its places, kind, segment or corner)``. ``ring``: the nodes of the rings one after
    the other, ``start`` their bounds, ``arc`` the distance along each ring at rest (with,
    after its last node, its length); a point does not see its own segment, the two next to
    it, nor those closer than ``apart`` along the ring at rest. ``near[0]``
    receives the smallest distance found."""
    out = np.empty((256, 5), np.int64)
    count = 0
    near[0] = math.inf
    for r in range(len(start) - 1):
        s0 = start[r]
        n = start[r + 1] - s0
        first = s0 + r
        total = arc[first + n]
        px, py = np.empty(n + 1), np.empty(n + 1)
        for i in range(n):
            px[i], py[i] = x[ring[s0 + i]], y[ring[s0 + i]]
        px[n], py[n] = px[0], py[0]
        boxes = (n + BOX - 1) // BOX
        box = np.empty((boxes, 4))
        for k in range(boxes):
            a, b = k * BOX, min((k + 1) * BOX, n) + 1
            box[k, 0], box[k, 1] = px[a:b].min() - skin, px[a:b].max() + skin
            box[k, 2], box[k, 3] = py[a:b].min() - skin, py[a:b].max() + skin
        for i in range(n):
            sa, sb = arc[first + i], arc[first + i + 1]
            for g in range(len(PLACES)):
                t = PLACES[g]
                qx, qy = (1.0 - t) * px[i] + t * px[i + 1], (1.0 - t) * py[i] + t * py[i + 1]
                sq = (1.0 - t) * sa + t * sb
                for k in range(boxes):
                    if qx < box[k, 0] or qx > box[k, 1] or qy < box[k, 2] or qy > box[k, 3]:
                        continue
                    for j in range(k * BOX, min((k + 1) * BOX, n)):
                        if not _seen(arc, first, n, i, j, sq, total, apart):
                            continue
                        ux, uy = px[j + 1] - px[j], py[j + 1] - py[j]
                        wx, wy = qx - px[j], qy - py[j]
                        corner = wx * wx + wy * wy
                        tau = (wx * ux + wy * uy) / (ux * ux + uy * uy)
                        tau = min(1.0, max(0.0, tau))
                        dx, dy = wx - tau * ux, wy - tau * uy
                        dist = math.sqrt(dx * dx + dy * dy)
                        near[0] = min(near[0], dist)
                        if dist >= skin:
                            continue  # (its first corner is further still)
                        before = j - 1 if j > 0 else n - 1
                        both = corner < skin * skin and _seen(
                            arc, first, n, i, before, sq, total, apart)  # fmt: skip
                        if count + 2 > len(out):
                            bigger = np.empty((2 * len(out), 5), np.int64)
                            bigger[:count] = out[:count]
                            out = bigger
                        out[count] = (r, i, g, 0, j)
                        count += 1
                        if both:  # the corner between two segments seen
                            out[count] = (r, i, g, 1, j)
                            count += 1
    return out[:count]


@njit(cache=True)
def touching_forces(x, y, ring, start, arc, pairs, skin, smooth, stiff, tangent, f, nodes, ke):
    """The energy of the pairs of :func:`facing_pairs`, their forces added to ``f`` (``2
    n``), and, with ``tangent``, their matrices ``ke[p, 8, 8]`` on the four nodes
    ``nodes[p]`` (the two of the point, the two of the segment; along x, then along y).
    Each pair of facing places is met twice (either edge holds the points in turn): half of
    the energy each. A corner counts negatively, so that a straight edge cut in segments
    presses as a whole one (theory notes, §423)."""
    n = len(x)
    energy = 0.0
    e_n, b_n, b_e = np.empty(8), np.empty(8), np.empty(8)
    for p in range(len(pairs)):
        r, i, g, kind, j = pairs[p]
        s0, count = start[r], start[r + 1] - start[r]
        i2 = i + 1 if i + 1 < count else 0
        j2 = j + 1 if j + 1 < count else 0
        a, b, c, d = ring[s0 + i], ring[s0 + i2], ring[s0 + j], ring[s0 + j2]
        nodes[p, 0], nodes[p, 1], nodes[p, 2], nodes[p, 3] = a, b, c, d
        t = PLACES[g]
        weight = 0.5 * SHARES[g] * (arc[s0 + r + i + 1] - arc[s0 + r + i])  # half: see above
        qx, qy = (1.0 - t) * x[a] + t * x[b], (1.0 - t) * y[a] + t * y[b]
        inside = False
        if kind == 1:
            weight = -weight
            tau = 0.0
        else:
            ux, uy = x[d] - x[c], y[d] - y[c]
            length = math.sqrt(ux * ux + uy * uy)
            ex, ey = ux / length, uy / length
            tau = ((qx - x[c]) * ex + (qy - y[c]) * ey) / length
            inside = 0.0 < tau < 1.0
            tau = min(1.0, max(0.0, tau))
        dx = qx - (1.0 - tau) * x[c] - tau * x[d]
        dy = qy - (1.0 - tau) * y[c] - tau * y[d]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist <= 1e-14:
            return math.inf
        phi, p1, p2 = _press(dist, skin, smooth, stiff)
        energy += weight * phi
        nx, ny = dx / dist, dy / dist
        shape = (1.0 - t, t, -(1.0 - tau), -tau)
        for k in range(4):
            b_n[k], b_n[4 + k] = nx * shape[k], ny * shape[k]
        for k in range(4):
            f[nodes[p, k]] += weight * p1 * b_n[k]
            f[n + nodes[p, k]] += weight * p1 * b_n[4 + k]
        if not tangent:
            continue
        if inside:
            along = (0.0, 0.0, -1.0, 1.0)
            for k in range(4):
                b_e[k], b_e[4 + k] = ex * shape[k], ey * shape[k]
                e_n[k], e_n[4 + k] = nx * along[k], ny * along[k]
            for k in range(8):
                for m in range(8):
                    curved = (
                        -(b_e[k] * e_n[m] + e_n[k] * b_e[m]) / length
                        - (dist / (length * length)) * e_n[k] * e_n[m]
                    )
                    ke[p, k, m] = weight * (p2 * b_n[k] * b_n[m] + p1 * curved)
        else:
            for k in range(4):
                b_e[k], b_e[4 + k] = -ny * shape[k], nx * shape[k]
            for k in range(8):
                for m in range(8):
                    ke[p, k, m] = weight * (p2 * b_n[k] * b_n[m] + p1 / dist * b_e[k] * b_e[m])
    return energy


@njit(cache=True)
def rod_forces(x, y, ring, start, arc, which, cx, cy, radius, skin, smooth, stiff, tangent):
    """The forces of a rigid rod of centre ``(cx, cy)`` on the edges of the rings: the energy,
    the forces of the edges on the rod, the nodes, the forces and the matrices of the
    points that it presses (three nodes: the two of the segment, then the rod)."""
    gauss = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))
    core = radius - skin
    nodes = []
    fe, ke = [], []
    energy = 0.0
    b_n, b_t = np.empty(6), np.empty(6)
    for r in range(len(start) - 1):
        if which >= 0 and r != which:
            continue
        s0, count = start[r], start[r + 1] - start[r]
        for i in range(count):
            i2 = i + 1 if i + 1 < count else 0
            a, b = ring[s0 + i], ring[s0 + i2]
            half = 0.5 * (arc[s0 + r + i + 1] - arc[s0 + r + i])
            for g in range(2):
                t = gauss[g]
                dx = (1.0 - t) * x[a] + t * x[b] - cx
                dy = (1.0 - t) * y[a] + t * y[b] - cy
                d = math.sqrt(dx * dx + dy * dy)
                if d - core >= skin or d <= 1e-14:
                    continue
                phi, p1, p2 = _press(d - core, skin, smooth, stiff)
                energy += half * phi
                nx, ny = dx / d, dy / d
                shape = (1.0 - t, t, -1.0)
                force, matrix = np.empty(6), np.zeros((6, 6))
                for k in range(3):
                    b_n[k], b_n[3 + k] = nx * shape[k], ny * shape[k]
                    b_t[k], b_t[3 + k] = -ny * shape[k], nx * shape[k]
                for k in range(6):
                    force[k] = half * p1 * b_n[k]
                    if tangent:
                        for m in range(6):
                            matrix[k, m] = half * (p2 * b_n[k] * b_n[m] + p1 / d * b_t[k] * b_t[m])
                nodes.append((a, b))
                fe.append(force)
                ke.append(matrix)
    m = len(nodes)
    out_n, out_f, out_k = np.empty((m, 2), np.int64), np.empty((m, 6)), np.empty((m, 6, 6))
    for k in range(m):
        out_n[k, 0], out_n[k, 1] = nodes[k]
        out_f[k], out_k[k] = fe[k], ke[k]
    return energy, out_n, out_f, out_k


@njit(cache=True)
def crossings(x, y, ring, start, arc, apart):
    """The number of crossings between the segments of each ring of edges with themselves
    (a ring that crosses itself: material over material), but those of segments side by side
    or closer than ``apart`` along the ring at rest: the tip of a crease, below what the
    contact sees."""
    found = 0
    for r in range(len(start) - 1):
        s0, n = start[r], start[r + 1] - start[r]
        px, py = np.empty(n + 1), np.empty(n + 1)
        for i in range(n):
            px[i], py[i] = x[ring[s0 + i]], y[ring[s0 + i]]
        px[n], py[n] = px[0], py[0]
        order = np.argsort(np.minimum(px[:-1], px[1:]))
        for k in range(n):
            i = order[k]
            hi = max(px[i], px[i + 1])
            y_lo, y_hi = min(py[i], py[i + 1]), max(py[i], py[i + 1])
            for m in range(k + 1, n):
                j = order[m]
                if min(px[j], px[j + 1]) > hi:
                    break
                if min(py[j], py[j + 1]) > y_hi or max(py[j], py[j + 1]) < y_lo:
                    continue
                gap = abs(i - j)
                if gap <= 1 or gap == n - 1:
                    continue
                d1 = _side(px[i], py[i], px[i + 1], py[i + 1], px[j], py[j])
                d2 = _side(px[i], py[i], px[i + 1], py[i + 1], px[j + 1], py[j + 1])
                d3 = _side(px[j], py[j], px[j + 1], py[j + 1], px[i], py[i])
                d4 = _side(px[j], py[j], px[j + 1], py[j + 1], px[i + 1], py[i + 1])
                if d1 * d2 < 0.0 and d3 * d4 < 0.0:
                    k0, k1 = s0 + r + min(i, j), s0 + r + max(i, j)
                    along = arc[k1] - arc[k0 + 1]
                    back = arc[s0 + r + n] - arc[k1 + 1] + arc[k0]
                    if min(along, back) >= apart:
                        found += 1
    return found


@njit(cache=True, inline="always")
def _side(ax, ay, bx, by, px, py):
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)
