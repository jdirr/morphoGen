"""Courses of planar fibres by the regime-switching autoregressive model of Gaiselmann,
Thiedmann, Manke, Lehnert & Schmidt (2012, sec. 3).

A course is a polygonal track in its plane, started at its germ in a given direction and
described by the increments ``(a_i, l_i)``: ``l_i`` the length of its ``i``-th segment and
``a_i`` the change of direction from that segment to the next. It is a sequence of parts,
straight, left-curved or right-curved, governed by three bivariate autoregressive
processes of order two, ``Y_i = mu + A1 Y_(i-1) + A2 Y_(i-2) + e_i``, ``e_i`` normal of
covariance ``S``:

* the transitions (process 0): the part ``k`` is right-curved when the first component of
  ``Y_k`` is below -0.5, straight up to 0.5, left-curved above, and has ``max(q + 1,
  round(t))`` segments, ``t`` the second component (the map ``Phi`` of the paper, eq. 4);
* the curved parts (process 1) and the straight parts (process 2): the increments of the
  segments of a part, a trajectory of its own of the length of the part, the angle
  brought into ``[-pi, pi)`` and the length into ``[0, inf)`` (the map ``Psi``, eq. 5).

A right-curved part is a curved part travelled backwards (the paper's eq. 2): its
increments in reverse order, the angles negated so that it turns the other way. Every
trajectory starts in the stationary law of its process (its first two values drawn from
the stationary normal law of the companion form): the paper's burn-in of 150 steps, taken
to its limit. The course stops at the length ``length``, its last segment cut there.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit

_TWO_PI = 2.0 * math.pi


@njit(cache=True, inline="always")
def _normal():
    return np.random.standard_normal()  # noqa: NPY002 (the generator of Numba)


@njit(cache=True, inline="always")
def _stationary_pair(k, mean4, chol_state):
    """The values ``Y_(t-1)``, ``Y_t`` of the process ``k`` in its stationary law: four
    components ``(Y_t, Y_(t-1))`` of mean ``mean4[k]`` and Cholesky factor
    ``chol_state[k]``."""
    z0 = _normal()
    z1 = _normal()
    z2 = _normal()
    z3 = _normal()
    c = chol_state[k]
    x0 = mean4[k, 0] + c[0, 0] * z0
    x1 = mean4[k, 1] + c[1, 0] * z0 + c[1, 1] * z1
    x2 = mean4[k, 2] + c[2, 0] * z0 + c[2, 1] * z1 + c[2, 2] * z2
    x3 = mean4[k, 3] + c[3, 0] * z0 + c[3, 1] * z1 + c[3, 2] * z2 + c[3, 3] * z3
    return x2, x3, x0, x1  # Y_(t-1), then Y_t


@njit(cache=True, inline="always")
def _step(k, c0, c1, p0, p1, mu, a1, a2, chol_eps):
    """The next value of the process ``k`` after ``Y_t = (c0, c1)`` and ``Y_(t-1) = (p0,
    p1)``."""
    e0 = _normal()
    e1 = _normal()
    n0 = mu[k, 0] + a1[k, 0, 0] * c0 + a1[k, 0, 1] * c1 + a2[k, 0, 0] * p0 + a2[k, 0, 1] * p1
    n1 = mu[k, 1] + a1[k, 1, 0] * c0 + a1[k, 1, 1] * c1 + a2[k, 1, 0] * p0 + a2[k, 1, 1] * p1
    n0 += chol_eps[k, 0, 0] * e0
    n1 += chol_eps[k, 1, 0] * e0 + chol_eps[k, 1, 1] * e1
    return n0, n1


@njit(cache=True, inline="always")
def _wrap_angle(s):
    """``s - 2 k pi`` in ``[-pi, pi)``."""
    return s - _TWO_PI * math.floor((s + math.pi) / _TWO_PI)


@njit(cache=True)
def _part(kind, n, scale, mu, a1, a2, chol_eps, mean4, chol_state, out_a, out_l):
    """Fill ``out_a[:n]``, ``out_l[:n]`` with the increments of a part of ``n`` segments of
    the kind ``kind`` (-1 right-curved, 0 straight, 1 left-curved), lengths times
    ``scale``."""
    k = 2 if kind == 0 else 1
    p0, p1, c0, c1 = _stationary_pair(k, mean4, chol_state)
    for j in range(n):
        if j == 0:
            v0, v1 = p0, p1
        elif j == 1:
            v0, v1 = c0, c1
        else:
            v0, v1 = _step(k, c0, c1, p0, p1, mu, a1, a2, chol_eps)
            p0, p1, c0, c1 = c0, c1, v0, v1
        out_a[j] = _wrap_angle(v0)
        out_l[j] = scale * max(v1, 0.0)
    if kind == -1:  # travelled backwards: reversed, turning the other way
        for j in range(n // 2):
            ta, tl = out_a[j], out_l[j]
            out_a[j], out_l[j] = out_a[n - 1 - j], out_l[n - 1 - j]
            out_a[n - 1 - j], out_l[n - 1 - j] = ta, tl
        for j in range(n):
            out_a[j] = -out_a[j]


@njit(cache=True, inline="always")
def _part_shape(y0, y1, q):
    """The map ``Phi``: the kind and the number of segments of a part."""
    if y0 < -0.5:
        kind = -1
    elif y0 > 0.5:
        kind = 1
    else:
        kind = 0
    n = math.floor(y1 + 0.5)
    return kind, max(q + 1, n)


@njit(cache=True)
def _grow(arr, n):
    """A copy of the 1D array ``arr`` with room for ``n`` items at least."""
    out = np.empty(max(2 * arr.shape[0], n), dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


@njit(cache=True)
def _grow_rows(arr, n):
    """A copy of the 2D array ``arr`` with room for ``n`` rows at least."""
    out = np.empty((max(2 * arr.shape[0], n), arr.shape[1]), dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


@njit(cache=True, inline="always")
def _gap(x, y, x0, y0, x1, y1):
    """Distance from ``(x, y)`` to the rectangle ``[x0, x1] x [y0, y1]``."""
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.sqrt(dx * dx + dy * dy)


@njit(cache=True)
def clipped_courses(starts, directions, length, scale, q, mu, a1, a2, chol_eps, mean4,
                    chol_state, lo, hi, reach, keep_all, seed):  # fmt: skip
    """Segments ``(x0, y0, x1, y1)`` of the courses of fibres started at ``starts`` (n x
    2) in the directions ``directions`` (n angles), of length ``length``, and the fibre of
    each: all of them (``keep_all``), or those whose bounding box dilated by ``reach``
    meets the rectangle ``[lo, hi]`` (a course is left as soon as what remains of it
    cannot reach the rectangle any more)."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    n_fibres = starts.shape[0]
    seg = np.empty((1024, 4))
    fib = np.empty(1024, dtype=np.int64)
    count = 0
    buf_a = np.empty(64)
    buf_l = np.empty(64)
    rx0, ry0 = lo[0] - reach, lo[1] - reach
    rx1, ry1 = hi[0] + reach, hi[1] + reach
    for f in range(n_fibres):
        x, y = starts[f, 0], starts[f, 1]
        theta = directions[f]
        total = 0.0
        if not keep_all and _gap(x, y, rx0, ry0, rx1, ry1) > length:
            continue
        p0, p1, c0, c1 = _stationary_pair(0, mean4, chol_state)
        part = 0
        while total < length:
            if not keep_all and _gap(x, y, rx0, ry0, rx1, ry1) > length - total:
                break
            if part == 0:
                y0, y1 = p0, p1
            elif part == 1:
                y0, y1 = c0, c1
            else:
                y0, y1 = _step(0, c0, c1, p0, p1, mu, a1, a2, chol_eps)
                p0, p1, c0, c1 = c0, c1, y0, y1
            part += 1
            kind, n = _part_shape(y0, y1, q)
            if n > buf_a.shape[0]:
                buf_a = np.empty(2 * n)
                buf_l = np.empty(2 * n)
            _part(kind, n, scale, mu, a1, a2, chol_eps, mean4, chol_state, buf_a, buf_l)
            for j in range(n):
                step = min(buf_l[j], length - total)
                nx = x + step * math.cos(theta)
                ny = y + step * math.sin(theta)
                if step > 0.0 and (
                    keep_all
                    or (
                        max(x, nx) >= rx0
                        and min(x, nx) <= rx1
                        and max(y, ny) >= ry0
                        and min(y, ny) <= ry1
                    )
                ):
                    if count == seg.shape[0]:
                        seg = _grow_rows(seg, count + 1)
                        fib = _grow(fib, count + 1)
                    seg[count, 0], seg[count, 1] = x, y
                    seg[count, 2], seg[count, 3] = nx, ny
                    fib[count] = f
                    count += 1
                x, y = nx, ny
                total += step
                theta += buf_a[j]
                if total >= length:
                    break
    return seg[:count].copy(), fib[:count].copy()


@njit(cache=True)
def whole_courses(n_fibres, length, scale, q, mu, a1, a2, chol_eps, mean4, chol_state, seed):
    """The whole courses of ``n_fibres`` fibres started at the origin along the x axis:
    their vertices (V x 2), the first vertex of each fibre (``n_fibres + 1``), and their
    parts: kind (-1, 0, 1), number of segments (of the model: the last part of a fibre may
    be cut by its end), first segment (counted along all the fibres) and the first part of
    each fibre (``n_fibres + 1``)."""
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)
    verts = np.empty((4096, 2))
    vptr = np.zeros(n_fibres + 1, dtype=np.int64)
    kinds = np.empty(1024, dtype=np.int64)
    sizes = np.empty(1024, dtype=np.int64)
    firsts = np.empty(1024, dtype=np.int64)
    pptr = np.zeros(n_fibres + 1, dtype=np.int64)
    nv = 0
    n_parts = 0
    n_segments = 0
    buf_a = np.empty(64)
    buf_l = np.empty(64)
    for f in range(n_fibres):
        x, y, theta, total = 0.0, 0.0, 0.0, 0.0
        if nv == verts.shape[0]:
            verts = _grow_rows(verts, nv + 1)
        verts[nv, 0], verts[nv, 1] = x, y
        nv += 1
        p0, p1, c0, c1 = _stationary_pair(0, mean4, chol_state)
        part = 0
        while total < length:
            if part == 0:
                y0, y1 = p0, p1
            elif part == 1:
                y0, y1 = c0, c1
            else:
                y0, y1 = _step(0, c0, c1, p0, p1, mu, a1, a2, chol_eps)
                p0, p1, c0, c1 = c0, c1, y0, y1
            part += 1
            kind, n = _part_shape(y0, y1, q)
            if n > buf_a.shape[0]:
                buf_a = np.empty(2 * n)
                buf_l = np.empty(2 * n)
            _part(kind, n, scale, mu, a1, a2, chol_eps, mean4, chol_state, buf_a, buf_l)
            if n_parts == kinds.shape[0]:
                kinds = _grow(kinds, n_parts + 1)
                sizes = _grow(sizes, n_parts + 1)
                firsts = _grow(firsts, n_parts + 1)
            kinds[n_parts], sizes[n_parts], firsts[n_parts] = kind, n, n_segments
            n_parts += 1
            for j in range(n):
                step = min(buf_l[j], length - total)
                x += step * math.cos(theta)
                y += step * math.sin(theta)
                if nv == verts.shape[0]:
                    verts = _grow_rows(verts, nv + 1)
                verts[nv, 0], verts[nv, 1] = x, y
                nv += 1
                n_segments += 1
                total += step
                theta += buf_a[j]
                if total >= length:
                    break
        vptr[f + 1] = nv
        pptr[f + 1] = n_parts
    return (verts[:nv].copy(), vptr, kinds[:n_parts].copy(), sizes[:n_parts].copy(),
            firsts[:n_parts].copy(), pptr)  # fmt: skip
