"""The tractions that hold a crack closed, on the pixels of its plane
(:mod:`morphogen.fracture.front_bridges`).

The compliance of a half-plane crack, and the stiffness that is its inverse, are products of two
filters along its growth, one the transpose of the other, for each wave along its front. All is
compiled, the transform along the front as well, and frees the lock of Python: the fronts of
several planes grow side by side in threads.

Arrays in single precision, (points of the front, rows along the growth). ``roots`` holds the
cosines and the sines of the ``points`` angles of a turn, ``radices`` their number in factors
(:func:`radices`). A filter is a row of coefficients by wave, by growing distance, followed by
three zeros at least, and ``reach`` tells how many of them count.
"""

from __future__ import annotations

import numpy as np
from numba import njit

#: Zeros on both sides of the rows, so that four coefficients of a filter apply at a time
_PAD = 3


def radices(count: int) -> np.ndarray:
    """The factors of a number of points, by four as long as they can."""
    out, p = [], 4
    while count > 1:
        while count % p == 0:
            out.append(p)
            count //= p
        p = {4: 2, 2: 3}.get(p, p + 2)
    return np.array(out, dtype=np.int64)


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _transform(re, im, re2, im2, roots, radices, sign):
    """The Fourier transform along the first axis, ``sign`` that of the exponent, without a
    factor (Stockham's): the pair of arrays that holds it, then the other one."""
    count, width = re.shape
    done, rest = 1, count
    for p in radices:
        rest //= p
        for j in range(rest):
            for k in range(done):
                first = j * done + k
                if p == 4:
                    a, b = re[first], im[first]
                    c, d = re[first + rest * done], im[first + rest * done]
                    e, f = re[first + 2 * rest * done], im[first + 2 * rest * done]
                    g, h = re[first + 3 * rest * done], im[first + 3 * rest * done]
                    for s in range(4):
                        x, y = re2[(4 * j + s) * done + k], im2[(4 * j + s) * done + k]
                        u, v = roots[0, s * j * done], sign * roots[1, s * j * done]
                        if s % 2:
                            turn = sign * (2 - s)
                            for i in range(width):
                                x[i] = (u * (a[i] - e[i] - turn * (d[i] - h[i]))
                                        - v * (b[i] - f[i] + turn * (c[i] - g[i])))  # fmt: skip
                            for i in range(width):
                                y[i] = (u * (b[i] - f[i] + turn * (c[i] - g[i]))
                                        + v * (a[i] - e[i] - turn * (d[i] - h[i])))  # fmt: skip
                        else:
                            turn = np.float32(1 - s)
                            for i in range(width):
                                x[i] = (u * (a[i] + e[i] + turn * (c[i] + g[i]))
                                        - v * (b[i] + f[i] + turn * (d[i] + h[i])))  # fmt: skip
                            for i in range(width):
                                y[i] = (u * (b[i] + f[i] + turn * (d[i] + h[i]))
                                        + v * (a[i] + e[i] + turn * (c[i] + g[i])))  # fmt: skip
                    continue
                for s in range(p):
                    x, y = re2[(p * j + s) * done + k], im2[(p * j + s) * done + k]
                    x[:], y[:] = 0.0, 0.0
                    for q in range(p):
                        a, b = re[first + q * rest * done], im[first + q * rest * done]
                        turn = s * (q * rest + j) * done % count
                        u, v = roots[0, turn], sign * roots[1, turn]
                        for i in range(width):
                            x[i] += u * a[i] - v * b[i]
                        for i in range(width):
                            y[i] += u * b[i] + v * a[i]
        done *= p
        re, im, re2, im2 = re2, im2, re, im
    return re, im, re2, im2


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def _filter(factor, reach, field, out, back):
    """The products of a filter with the rows of a ``field`` (waves, 2, rows with their zeros),
    from the rows before each, or (``back``) after."""
    rows = field.shape[2] - 2 * _PAD
    for m in range(len(field)):
        for part in range(2):
            x, y = field[m, part], out[m, part]
            y[:] = 0.0
            for k in range(0, reach[m], 4):
                a, b, c, d = factor[m, k], factor[m, k + 1], factor[m, k + 2], factor[m, k + 3]
                if back:
                    to, x0, x1, x2, x3 = y[_PAD:], x[_PAD + k :], x[4 + k :], x[5 + k :], x[6 + k :]
                else:
                    to, x0, x1, x2, x3 = y[_PAD + k :], x[_PAD:], x[2:], x[1:], x
                for i in range(rows - k):
                    to[i] += a * x0[i] + b * x1[i] + c * x2[i] + d * x3[i]


@njit(cache=True, nogil=True, fastmath=True, inline="always")
def product(field, out, factor, reach, back, roots, radices, work, spectra):
    """The product of a ``field`` with a filter and then its transpose, for each wave along the
    front; the transpose first if ``back``. ``work``: four arrays (points, half of the rows);
    ``spectra``: two (waves, 2, rows with their zeros)."""
    points, rows = field.shape
    half = (rows + 1) // 2
    rest = rows - half
    re, im = work[0], work[1]  # (the second half of the rows is the imaginary part of the first)
    for j in range(points):
        re[j] = field[j, :half]
        im[j, :rest] = field[j, half:]
        im[j, rest:] = 0.0
    re, im, re2, im2 = _transform(re, im, work[2], work[3], roots, radices, -1.0)
    one, two = spectra[0], spectra[1]
    for m in range(len(one)):
        w = (points - m) % points
        a, b, c, d = re[m], im[m], re[w], im[w]
        x, y = one[m, 0, _PAD:], one[m, 1, _PAD:]
        for i in range(half):
            x[i] = 0.5 * (a[i] + c[i])
        for i in range(half):
            y[i] = 0.5 * (b[i] - d[i])
        x, y = x[half:], y[half:]
        for i in range(rest):
            x[i] = 0.5 * (b[i] + d[i])
        for i in range(rest):
            y[i] = 0.5 * (c[i] - a[i])
    _filter(factor, reach, one, two, back)
    _filter(factor, reach, two, one, not back)
    one[:, :, _PAD + rows :] = 0.0
    scale = np.float32(1.0 / points)
    for m in range(len(one)):
        w = (points - m) % points
        a, b, c, d = re[m], im[m], re[w], im[w]
        x, y = one[m, 0, _PAD:], one[m, 1, _PAD:]
        u, v = x[half:], y[half:]  # (with a zero after an odd number of rows)
        for i in range(half):
            c[i] = scale * (x[i] + v[i])
        for i in range(half):
            d[i] = scale * (u[i] - y[i])
        for i in range(half):
            a[i] = scale * (x[i] - v[i])
        for i in range(half):
            b[i] = scale * (y[i] + u[i])
    re, im, _, _ = _transform(re, im, re2, im2, roots, radices, 1.0)
    for j in range(points):
        out[j, :half] = re[j]
        out[j, half:] = im[j, :rest]


@njit(cache=True, nogil=True, fastmath=True)
def tractions(share, drive, opening, soft, stiff, reach, roots, radices, change, most):
    """The tractions of the unbroken part of the pixels (rows, points), broken by a ``share``,
    under the load that gives the crack behind them its ``opening`` (by row), and the energy that
    they keep from being released: :meth:`morphogen.fracture.front_bridges._Lattice.tractions`.
    From a first guess, the ``drive``, until no traction changes by more than ``change``, or after
    ``most`` steps."""
    rows, points = share.shape
    work = np.empty((4, points, (rows + 1) // 2), dtype=np.float32)
    spectra = np.zeros((2, points // 2 + 1, 2, rows + 2 * _PAD), dtype=np.float32)
    fields = np.empty((8, points, rows), dtype=np.float32)
    left, spring, t, r, z, d, push, force = fields
    for j in range(points):
        for i in range(rows):
            spring[j, i] = share[i, j]
            left[j, i] = 1.0 - spring[j, i]
            t[j, i] = drive[i, j] if left[j, i] > 0.0 else 0.0
            force[j, i] = left[j, i] * t[j, i]
    product(force, push, soft, reach, False, roots, radices, work, spectra)
    for j in range(points):
        for i in range(rows):
            r[j, i] = opening[i] - push[j, i] - spring[j, i] * t[j, i]
    before = 0.0
    for _ in range(most):
        for j in range(points):
            for i in range(rows):
                force[j, i] = left[j, i] * r[j, i]
        product(force, z, stiff, reach, True, roots, radices, work, spectra)
        now = 0.0
        for j in range(points):
            for i in range(rows):
                z[j, i] += spring[j, i] * r[j, i]
                now += np.float64(force[j, i]) * z[j, i]
        turn = np.float32(now / before if before > 0.0 else 0.0)
        before = now
        for j in range(points):
            for i in range(rows):
                d[j, i] = z[j, i] + (turn * d[j, i] if turn > 0.0 else np.float32(0.0))
                force[j, i] = left[j, i] * d[j, i]
        product(force, push, soft, reach, False, roots, radices, work, spectra)
        load = 0.0
        for j in range(points):
            for i in range(rows):
                push[j, i] += spring[j, i] * d[j, i]
                load += np.float64(force[j, i]) * push[j, i]
        if not load > 0.0:
            break
        step, largest = np.float32(now / load), np.float32(0.0)
        for j in range(points):
            for i in range(rows):
                t[j, i] += step * d[j, i]
                r[j, i] -= step * push[j, i]
                if left[j, i] > 0.0:
                    largest = max(largest, abs(d[j, i]))
        if step * largest < change:
            break
    out, stored = np.empty((rows, points), dtype=np.float32), 0.0
    for j in range(points):
        for i in range(rows):
            held = left[j, i] > 0.0
            out[i, j] = t[j, i] if held else 0.0
            stored += 0.5 * np.float64(left[j, i] * t[j, i]) * (opening[i] + r[j, i])
    return out, stored
