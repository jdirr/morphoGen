"""A crack front of any shape in its plane, the reference of the first order of
morphogen.fracture.front.

A half-plane crack in an infinite body loaded far from its front, which is periodic along z (the
period is 1); ``k``: its stress intensity factors over that of the straight front. By finite
perturbations (Rice 1989; Bower & Ortiz 1990, 1991), written anew: when the points of the front
advance by ``da`` along its normals, these factors and the kernel ``D`` that gives them change by

    dk(s) = 1/(2 pi) PV int D(s, t) k(t) [da(t) - da'(t)] dt,
    dD(r, s) = 1/(2 pi) PV int D(r, t) D(s, t) [da(t) - da''(t)] dt,

``da'`` the translation of the whole front that moves s as it moves, ``da''`` the similarity that
moves r and s as they do, which leaves ``d = D |r - s|^2`` as it is (1 along a straight front).
``d`` is followed for the points less than two periods apart, and is ``k(r) k(s)`` further away.
"""

import math

import numpy as np

#: The periods on both sides that the integrals count, those of ``dk`` and those of ``dD``
WIDE, FAR = 6, 3
#: The points so near to each other, along the front, whose ``d`` is interpolated
NEAR = 5
#: The places of a unit disc over which the toughness is averaged
DISC = np.concatenate([[0], np.exp(1j * np.pi * np.arange(6) / 3) / 2,
                       np.exp(1j * np.pi * (np.arange(12) + 0.5) / 6)])  # fmt: skip


class AnyFront:
    """The front, straight at first: its points ``p = x + i z``, ``k`` and ``d``."""

    def __init__(self, n: int, x: float = 0.0):
        self.n = n
        self.p = x + 1j * (np.arange(n) + 0.5) / n
        self.k, self.d = np.ones(n), np.ones((n, 3 * n))  # (the periods -1, 0 and 1)

    def normals(self, p):
        """The normals of a front, and the length for which each of its points stands."""
        along = (np.r_[p[1:], p[0] + 1j] - np.r_[p[-1] - 1j, p[:-1]]) / 2
        return -1j * along / np.abs(along), np.abs(along)

    def kernel(self, p, k, d, turn: int):
        """``D`` between the points and their images ``turn`` periods away, with the weights of a
        principal value taken on equal steps without its middle one."""
        n = self.n
        near = np.abs(np.arange(n) + turn * n - np.arange(n)[:, None])
        weight = np.select([near == 0, near == 1, near == 2], [0.0, 5 / 3, 5 / 6], 1.0)
        away = np.abs(p + 1j * turn - p[:, None]) ** 2
        known = d[:, (turn + 1) * n : (turn + 2) * n] if abs(turn) <= 1 else k[:, None] * k
        return known * weight / np.where(away > 0, away, np.inf)

    def response(self, p, k, d):
        """The matrix that gives ``dk`` for the advances of the points."""
        normal, length = self.normals(p)
        whole = sum(self.kernel(p, k, d, m) for m in range(-WIDE, WIDE + 1))
        whole = whole + k[:, None] * k * 2 / (WIDE + 0.5)  # (the periods beyond)
        out = whole * length * k / (2 * math.pi)
        np.fill_diagonal(out, 0.0)
        turned = (normal[:, None] * normal.conj()).real
        return out - np.diag((out * turned).sum(axis=1))

    def change(self, p, k, d, da):
        """``dD`` between the points and those of three periods."""
        n, normal, length = self.n, *self.normals(p)
        turns = range(-FAR, FAR + 1)
        parts = {m: self.kernel(p, k, d, m) for m in range(-FAR - 1, FAR + 2)}
        one = np.hstack([parts[m] * length for m in turns])
        other = np.vstack([np.hstack([parts[m - j].T for j in (-1, 0, 1)]) for m in turns])
        points = np.concatenate([p + 1j * m for m in turns])
        way = np.tile(normal.conj(), len(turns))
        moved, still, turned = (one * np.tile(da, len(turns))) @ other, (one * way) @ other, (
            one * way * points) @ other  # fmt: skip
        own, ends = da * normal, np.concatenate([p - 1j, p, p + 1j])
        near = np.abs(np.arange(3 * n) - n - np.arange(n)[:, None]) < NEAR
        spin = (np.tile(own, 3) - own[:, None]) / np.where(near, 1.0, ends - p[:, None])
        taken = own[:, None] * still + spin * (turned - p[:, None] * still)
        return np.where(near, 0.0, moved - taken.real) / (2 * math.pi)

    def finished(self, d):
        """``d`` near the diagonal, where it leaves 1 as the square of the distance, and its
        symmetry."""
        rows, n = np.arange(self.n), self.n
        for side in (-1, 1):
            end = d[rows, n + rows + side * NEAR] - 1
            for j in range(NEAR):
                d[rows, n + rows + side * j] = 1 + end * (j / NEAR) ** 2
        parts = d.reshape(n, 3, n)
        return (0.5 * (parts + parts[:, ::-1].transpose(2, 1, 0))).reshape(n, 3 * n)

    def moved(self, state, da):
        """The front after the advances ``da``, at the rates of a ``state``."""
        p = self.p + da * self.normals(state[0])[0]
        away = np.abs(np.concatenate([p - 1j, p, p + 1j]) - p[:, None]) ** 2
        d = self.finished(self.d + self.change(*state, da) * away)
        return p, self.k + self.response(*state) @ da, d

    def advance(self, da):
        """Moves the front, by the rule of the middle point."""
        half = self.moved((self.p, self.k, self.d), 0.5 * da)
        self.p, self.k, self.d = self.moved(half, da)

    def spread(self):
        """Spreads the points along the front again."""
        n, turns = self.n, np.arange(-2, 3)
        points = np.concatenate([self.p + 1j * m for m in turns])
        s = np.r_[0.0, np.cumsum(np.abs(np.diff(points)))]
        new = s[2 * n] + np.arange(n) / n * (s[3 * n] - s[2 * n])
        at = np.searchsorted(s, new, side="right") - 1
        share = (new - s[at]) / (s[at + 1] - s[at])
        k = _between(np.tile(self.k, 5), at, share)
        far = self.k[:, None] * self.k
        three = np.concatenate([at - n, at, at + n])
        d = _between(np.hstack([far, self.d, far]).T, three, np.tile(share, 3)).T
        far = self.k[:, None] * k
        rows = np.vstack([np.hstack([d[:, n:], far]), d, np.hstack([far, d[:, :-n]])])
        self.d = self.finished(_between(rows, at - n, share))
        self.p, self.k = _between(points, at, share, False), k

    def balance(self) -> float:
        """The mean of ``k^2`` along z: 1 for any front."""
        normal, length = self.normals(self.p)
        return float((self.k**2 * length) @ normal.real)


def _between(values, at, share, bounded: bool = True):
    """The rows ``at + share`` of ``values``, by cubics; ``bounded`` by the two about them."""
    a, b, c, d = (values[at + j] for j in (-1, 0, 1, 2))
    t = share.reshape(-1, *[1] * (values.ndim - 1))
    out = -t * (t - 1) * (t - 2) / 6 * a + (t + 1) * (t - 1) * (t - 2) / 2 * b
    out = out - (t + 1) * t * (t - 2) / 2 * c + (t + 1) * t * (t - 1) / 6 * d
    return np.clip(out, np.minimum(b, c), np.maximum(b, c)) if bounded else out


def crossing(inside, contrast: float, until: float, *, n: int = 64, blur: float = 0.15,
             start: float = 0.0, enough: float = 0.9):  # fmt: skip
    """The front that crosses the plane of toughness (an energy) 1, or ``contrast`` at the points
    ``inside``, up to ``until``: for each step, its mean position, the energy release rate that it
    needs (that of the straight front), and the :meth:`AnyFront.balance`. The toughness of a point
    is the mean of the plane over a disc about it, of radius ``blur`` times the distance between
    the points. Stops once the need falls below ``enough`` times the largest one."""
    front, disc, out, c = AnyFront(n, start), DISC * blur / n, [], 1.0

    def tough(p):
        share = inside((p[:, None] + disc).ravel()).reshape(n, -1).mean(axis=1)
        return np.sqrt(1 + (contrast - 1) * share)

    while front.p.real.min() < until:
        normal, length = front.normals(front.p)
        response, step = front.response(front.p, front.k, front.d), length.mean()
        gamma = tough(front.p)
        rise = np.maximum(tough(front.p + 0.5 * blur / n * normal) - gamma, 0) / (0.5 * blur / n)
        goal, da = 0.3 * step, np.full(n, np.inf)
        while da.max() > 0.42 * step:  # of a mean advance, no point too far
            goal = goal if np.isinf(da.max()) else 0.95 * goal * 0.4 * step / da.max()
            da, load = _advances(front.k, response, gamma, rise * c, length, goal)
        c = load
        out.append((front.p.real.mean(), 1 / load**2, front.balance()))
        if 1 / load**2 < enough * max(v[1] for v in out):
            break
        front.advance(da)
        if len(out) % 2 == 0:
            front.spread()
    return np.array(out), front


def _advances(k, response, gamma, rise, length, goal):
    """The advances of the points of a front, of mean ``goal``, and the inverse ``c`` of the load
    at which they stop: ``k + response da = c gamma + rise da`` where ``da > 0``, less than ``c
    gamma`` where the front is held."""
    free = k / gamma > 0.98 * np.max(k / gamma)
    for turn in range(300):
        at = np.flatnonzero(free)
        system = np.zeros((len(at) + 1, len(at) + 1))
        system[:-1, :-1] = response[np.ix_(at, at)] - np.diag(rise[at])
        system[:-1, -1], system[-1, :-1] = -gamma[at], length[at]
        *own, c = np.linalg.solve(system, np.r_[-k[at], goal * length.sum()])
        da = np.zeros(len(k))
        da[at] = own
        new = np.where(free, da >= -1e-13, k + response @ da > gamma * c * (1 + 1e-9))
        if not new.any():
            new[np.argmax(k / gamma)] = True
        if np.array_equal(new, free):
            break
        if turn > 40:  # one change at a time
            changed = np.flatnonzero(new != free)
            one = changed[7 * turn % len(changed)]
            new = np.where(np.arange(len(k)) == one, new, free)
        free = new
    return da, c
