"""Lattice gases of random media (Jeulin 2021, §16.5; Frisch, Hasslacher & Pomeau 1986;
Decker & Jeulin 1997): particles of unit speed on the nodes of a hexagonal lattice, at most
one per velocity (six directions and rest: seven channels, the binary images of the
"molecular dynamics of the poor"), propagated to their neighbours and redistributed at each
node by collisions that keep its mass and momentum.

The collisions here draw the new state of a node uniformly among the states of the same
mass and momentum (the most collisions FHP allows, rest particles included: an FHP-III
gas), and the species of the particles of a node are then shuffled over its occupied
channels (the marks "randomly distributed after the collisions", §16.5.5). Three uses of
the book:

* **Schlögl, creation and annihilation** (§16.5.6, Dab & Boon): at a node of ``n``
  particles, one is annihilated with probability ``(n/7) P10(n)`` and one created with
  ``(1 - n/7) P01(n)``, the reaction ``R`` iterated ``ν`` times per cycle ``R^ν ∘ C ∘ T``;
  with the book's ``P01(3) = 0.24``, ``P01(4) = 0.08``, ``P01(5) = 0.04``, ``P10(1) =
  0.15``, ``P10(2) = 0.1``, the nodes settle at 0 or 6 particles (6 has no annihilation
  and no creation above it), regions of the two states growing from the fluctuations;
* **reactive decomposition of k species** (§16.5.6): a particle of a species with ``n_α =
  1`` or 2 particles at its node changes to each other species with probability ``P(n_α)``
  (0.1 and 0.05), the number of particles of each node kept, so that the species separate;
* **aggregation of a suspension** (§16.5.5, Fig. 16.14–16.15): particles of a fluid and of
  a suspension; a particle of the suspension sticks with probability ``p+`` where the
  aggregate lies ahead of it (rule A: in its direction; B: in a cone of 120°; C: two of the
  three nodes of that cone), the aggregated nodes bouncing the particles back.
"""

from __future__ import annotations

import numpy as np
from numba import njit

#: The neighbours of a node in the six directions (60° apart, from +x), on even and odd
#: rows (odd rows shifted by half a node along x)
DI_EVEN = np.array([1, 0, -1, -1, -1, 0], dtype=np.int64)
DI_ODD = np.array([1, 1, 0, -1, 0, 1], dtype=np.int64)
DJ = np.array([0, 1, 1, 0, -1, -1], dtype=np.int64)
#: The velocities of the six directions in units (1/2, √3/2)
EX = np.array([2, 1, -1, -2, -1, 1], dtype=np.int64)
EY = np.array([0, 1, 1, 0, -1, -1], dtype=np.int64)

#: The book's probabilities of creation P01(n), n = 0..7, and annihilation P10(n)
SCHLOGL_CREATION = (0.0, 0.0, 0.0, 0.24, 0.08, 0.04, 0.0, 0.0)
SCHLOGL_ANNIHILATION = (0.0, 0.15, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0)


def collision_classes():
    """The states of a node (7 bits) grouped by mass and momentum: for each state the start
    and size of its class in the flat array of members."""
    keys = {}
    for s in range(128):
        mass = bin(s).count("1")
        px = sum(int(EX[c]) for c in range(6) if s >> c & 1)
        py = sum(int(EY[c]) for c in range(6) if s >> c & 1)
        keys.setdefault((mass, px, py), []).append(s)
    members, start, size = [], np.zeros(128, np.int64), np.zeros(128, np.int64)
    for group in keys.values():
        first = len(members)
        members.extend(group)
        for s in group:
            start[s], size[s] = first, len(group)
    return np.array(members, dtype=np.int64), start, size


@njit(cache=True)
def _propagate(occ, spec, solid, new_occ, new_spec):
    nx, ny = occ.shape
    new_occ[:] = 0
    new_spec[:] = 0
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0:
                continue
            for c in range(7):
                if not (s >> c) & 1:
                    continue
                ti, tj, cc = i, j, c
                if c < 6:
                    di = DI_ODD[c] if j & 1 else DI_EVEN[c]
                    ti, tj = (i + di) % nx, (j + DJ[c]) % ny
                    if solid[ti, tj]:  # bounced back by the aggregate
                        ti, tj, cc = i, j, (c + 3) % 6
                new_occ[ti, tj] |= 1 << cc
                new_spec[ti, tj, cc] = spec[i, j, c]


@njit(cache=True)
def _collide(occ, spec, solid, members, start, size, u):
    """New states of the nodes, uniform in their class; their species shuffled."""
    nx, ny = occ.shape
    kinds = np.empty(7, np.uint8)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0 or solid[i, j]:
                continue
            m = members[start[s] + min(int(u[i, j, 0] * size[s]), size[s] - 1)]
            n = 0
            for c in range(7):
                if (s >> c) & 1:
                    kinds[n] = spec[i, j, c]
                    n += 1
            for k in range(n - 1, 0, -1):  # Fisher–Yates
                r = min(int(u[i, j, 1 + (k % 6)] * (k + 1)), k)
                kinds[k], kinds[r] = kinds[r], kinds[k]
            spec[i, j, :] = 0
            k = 0
            for c in range(7):
                if (m >> c) & 1:
                    spec[i, j, c] = kinds[k]
                    k += 1
            occ[i, j] = m


@njit(cache=True)
def _schlogl(occ, spec, creation, annihilation, u):
    nx, ny = occ.shape
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            n = 0
            for c in range(7):
                n += (s >> c) & 1
            down = n / 7.0 * annihilation[n]
            up = (1.0 - n / 7.0) * creation[n]
            r = u[i, j, 0]
            if r < down:  # one particle annihilated, a random one
                pick = min(int(u[i, j, 1] * n), n - 1)
                for c in range(7):
                    if (s >> c) & 1:
                        if pick == 0:
                            occ[i, j] = s & ~(1 << c)
                            spec[i, j, c] = 0
                            break
                        pick -= 1
            elif r < down + up:  # one created, in a random empty channel
                pick = min(int(u[i, j, 1] * (7 - n)), 6 - n)
                for c in range(7):
                    if not (s >> c) & 1:
                        if pick == 0:
                            occ[i, j] = s | (1 << c)
                            spec[i, j, c] = 1
                            break
                        pick -= 1


@njit(cache=True)
def _decompose(occ, spec, species, change, u):
    """A particle of a species with ``n`` particles at its node changes to each other
    species with probability ``change[n]``."""
    nx, ny = occ.shape
    counts = np.zeros(species + 1, np.int64)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0:
                continue
            counts[:] = 0
            for c in range(7):
                if (s >> c) & 1:
                    counts[spec[i, j, c]] += 1
            for c in range(7):
                if not (s >> c) & 1:
                    continue
                a = spec[i, j, c]
                p = change[counts[a]] if counts[a] < change.shape[0] else 0.0
                r = u[i, j, c]
                if r < (species - 1) * p:  # to one of the others, uniformly
                    b = 1 + int(r / p) if p > 0 else a
                    if b >= a:
                        b += 1
                    spec[i, j, c] = min(b, species)


@njit(cache=True)
def _aggregate(occ, spec, solid, rule, sticking, u):
    """Suspension particles (species 2) whose aggregate lies ahead stick with probability
    ``sticking``: their node joins the aggregate (its particles absorbed)."""
    nx, ny = occ.shape
    joined = np.zeros((nx, ny), np.uint8)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0 or solid[i, j]:
                continue
            for c in range(6):
                if not ((s >> c) & 1) or spec[i, j, c] != 2:
                    continue
                hits = 0
                for dc in (-1, 0, 1):
                    if rule == 0 and dc != 0:
                        continue
                    d = (c + dc) % 6
                    di = DI_ODD[d] if j & 1 else DI_EVEN[d]
                    hits += solid[(i + di) % nx, (j + DJ[d]) % ny]
                ok = hits >= 1 if rule < 2 else hits >= 2
                if ok and u[i, j, c] < sticking:
                    joined[i, j] = 1
                    break
    for i in range(nx):
        for j in range(ny):
            if joined[i, j]:
                solid[i, j] = 1
                occ[i, j] = 0
                spec[i, j, :] = 0


def simulate(mode: str, shape, rng: np.random.Generator, *, steps: int, density: float,
             species: int = 3, rounds: int = 3, creation=SCHLOGL_CREATION,
             annihilation=SCHLOGL_ANNIHILATION, change=(0.0, 0.1, 0.05),
             rule: str = "A", sticking: float = 1.0, suspension: float = 0.15,
             seeds=None):  # fmt: skip
    """Run a lattice gas of ``shape = (nx, ny)`` nodes (``ny`` even, periodic) from
    ``density`` particles per node on average, the channels filled independently: the
    occupation bits, species of each channel and aggregated nodes after ``steps`` cycles."""
    nx, ny = (int(n) for n in shape)
    if ny % 2:
        raise ValueError("lattice gas: an even number of rows (the lattice is periodic)")
    if not 0.0 < density <= 7.0:
        raise ValueError("density: particles per node, in (0, 7]")
    members, start, size = collision_classes()
    filled = rng.random((nx, ny, 7)) < density / 7.0
    occ = np.zeros((nx, ny), np.uint8)
    for c in range(7):
        occ |= filled[:, :, c].astype(np.uint8) << c
    spec = np.zeros((nx, ny, 7), np.uint8)
    if mode == "decomposition":
        spec[filled] = 1 + rng.integers(0, species, int(filled.sum()))
    elif mode == "aggregation":
        spec[filled] = np.where(rng.random(int(filled.sum())) < suspension, 2, 1)
    else:
        spec[filled] = 1
    solid = np.zeros((nx, ny), np.uint8)
    if mode == "aggregation":
        for i, j in seeds if seeds is not None else [(nx // 2, ny // 2)]:
            solid[i % nx, j % ny] = 1
            occ[i % nx, j % ny] = 0
            spec[i % nx, j % ny] = 0
    creation = np.asarray(creation, dtype=float)
    annihilation = np.asarray(annihilation, dtype=float)
    change = np.asarray(change, dtype=float)
    code = {"A": 0, "B": 1, "C": 2}[rule]
    new_occ, new_spec = np.empty_like(occ), np.empty_like(spec)
    for _ in range(int(steps)):
        _propagate(occ, spec, solid, new_occ, new_spec)
        occ, new_occ = new_occ, occ
        spec, new_spec = new_spec, spec
        _collide(occ, spec, solid, members, start, size, rng.random((nx, ny, 7)))
        if mode == "schlogl":
            for _ in range(int(rounds)):
                _schlogl(occ, spec, creation, annihilation, rng.random((nx, ny, 2)))
        elif mode == "decomposition":
            for _ in range(int(rounds)):
                _decompose(occ, spec, int(species), change, rng.random((nx, ny, 7)))
        elif mode == "aggregation":
            _aggregate(occ, spec, solid, code, float(sticking), rng.random((nx, ny, 7)))
    return occ, spec, solid


def counts(occ) -> np.ndarray:
    """The number of particles of each node."""
    return sum(((occ >> c) & 1).astype(np.int64) for c in range(7))


def neighbourhood_sum(field) -> np.ndarray:
    """The sum of a field over each node and its six neighbours (periodic)."""
    f = np.asarray(field, dtype=float)
    out = f.copy()
    j_odd = (np.arange(f.shape[1]) % 2 == 1)[None, :]
    for c in range(6):
        even = np.roll(np.roll(f, -int(DI_EVEN[c]), axis=0), -int(DJ[c]), axis=1)
        odd = np.roll(np.roll(f, -int(DI_ODD[c]), axis=0), -int(DJ[c]), axis=1)
        out += np.where(j_odd, odd, even)
    return out
