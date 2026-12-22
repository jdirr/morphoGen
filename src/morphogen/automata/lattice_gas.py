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
  three nodes of that cone), the aggregated nodes bouncing the particles back. Its variants
  (§16.5.5, Figs. 16.16–16.17): the **disintegration** of the aggregate, each node with a
  free neighbour leaving it with probability ``p-`` as a particle of the suspension (more
  compact aggregates); the **continuous germination** of new seeds, each free node becoming
  one with a probability per cycle (a dispersion of the sizes of the aggregates); a **vertical
  force**, the particles of the suspension moving up turned down with a probability per
  cycle, over a cold plate closing the bottom of the field (dendritic solidification; with a
  disintegration, a packing); and **multiphase aggregates**, suspensions of several colours
  sticking to an aggregate of colour ``j`` with the probability ``p_ij`` of a matrix;
* **scatterers** (§16.5.6): nodes where the velocities of the particles are reversed at each
  cycle instead of colliding, slowing the diffusion;
* **coating by projected droplets** (§16.5.6, Fig. 16.21; Rothman & Keller 1988): an
  immiscible gas of two colours, each node's collision choosing among the states of the same
  mass and momentum, and the colours over its particles, the one whose flux of colour is the
  most aligned with the field of colour of its neighbours (a surface tension that keeps the
  droplets whole); the droplets, deflected down with the probability ``P_f``, solidify where
  their particles point at the substrate or at the solid, with the probability ``P_a`` of
  their node (two values over the nodes: temperatures that vary).
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit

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
def _collide(occ, spec, solid, members, start, size, u, scatter):
    """New states of the nodes, uniform in their class; their species shuffled. At the
    scatterers, the velocities reversed instead."""
    nx, ny = occ.shape
    kinds = np.empty(7, np.uint8)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0 or solid[i, j]:
                continue
            if scatter[i, j]:
                m = s & 64  # the rest particle stays
                for c in range(6):
                    if (s >> c) & 1:
                        m |= 1 << ((c + 3) % 6)
                rev = spec[i, j, :].copy()
                for c in range(6):
                    spec[i, j, (c + 3) % 6] = rev[c]
                occ[i, j] = m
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
def _aggregate(occ, spec, solid, colour, rule, affinity, u):
    """Suspension particles (species ``2 + i``, colour ``i``) whose aggregate lies ahead
    stick with the probability ``affinity[i, j]``, ``j`` the colour of the aggregate met:
    their node joins the aggregate with their colour (its particles absorbed)."""
    nx, ny = occ.shape
    joined = np.zeros((nx, ny), np.uint8)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0 or solid[i, j]:
                continue
            for c in range(6):
                if not ((s >> c) & 1) or spec[i, j, c] < 2:
                    continue
                k = spec[i, j, c] - 2
                hits = 0
                met = -1
                for dc in (0, -1, 1):
                    if rule == 0 and dc != 0:
                        continue
                    d = (c + dc) % 6
                    di = DI_ODD[d] if j & 1 else DI_EVEN[d]
                    ni, nj = (i + di) % nx, (j + DJ[d]) % ny
                    if solid[ni, nj] == 1:
                        hits += 1
                        if met < 0:
                            met = max(int(colour[ni, nj]) - 1, 0)
                ok = hits >= 1 if rule < 2 else hits >= 2
                if ok and u[i, j, c] < affinity[k, met]:
                    joined[i, j] = k + 1
                    break
    for i in range(nx):
        for j in range(ny):
            if joined[i, j]:
                solid[i, j] = 1
                colour[i, j] = joined[i, j]
                occ[i, j] = 0
                spec[i, j, :] = 0


@njit(cache=True)
def _disintegrate(occ, spec, solid, colour, fixed, leave, u):
    """Each aggregated node (not a seed nor the plate) with a free neighbour leaves the
    aggregate with the probability ``leave[colour - 1]``: a particle of the suspension of its
    colour, moving toward a free neighbour."""
    nx, ny = occ.shape
    gone = np.zeros((nx, ny), np.int8)
    for i in range(nx):
        for j in range(ny):
            if solid[i, j] != 1 or fixed[i, j]:
                continue
            p = leave[max(int(colour[i, j]) - 1, 0)]
            if p <= 0.0 or u[i, j, 0] >= p:
                continue
            free = 0
            for c in range(6):
                di = DI_ODD[c] if j & 1 else DI_EVEN[c]
                if solid[(i + di) % nx, (j + DJ[c]) % ny] == 0:
                    free += 1
            if free == 0:
                continue
            pick = min(int(u[i, j, 1] * free), free - 1)
            for c in range(6):
                di = DI_ODD[c] if j & 1 else DI_EVEN[c]
                if solid[(i + di) % nx, (j + DJ[c]) % ny] == 0:
                    if pick == 0:
                        gone[i, j] = c + 1
                        break
                    pick -= 1
    for i in range(nx):
        for j in range(ny):
            if gone[i, j]:
                c = gone[i, j] - 1
                solid[i, j] = 0
                occ[i, j] = 1 << c
                spec[i, j, :] = 0
                spec[i, j, c] = 1 + colour[i, j]
                colour[i, j] = 0


@njit(cache=True)
def _deflect(occ, spec, solid, probability, lightest, u):
    """The particles of species ``lightest`` and above moving up turned down (their
    vertical velocity reversed) with ``probability``, where the channel down is free: a
    force along ``-y``."""
    nx, ny = occ.shape
    for i in range(nx):
        for j in range(ny):
            s = np.int64(occ[i, j])
            if s == 0 or solid[i, j]:
                continue
            for k in range(2):
                up, down = (1, 5) if k == 0 else (2, 4)
                if (s >> up) & 1 and not (s >> down) & 1 and spec[i, j, up] >= lightest:
                    if u[i, j, k] < probability:
                        s = (s & ~(np.int64(1) << up)) | (np.int64(1) << down)
                        spec[i, j, down] = spec[i, j, up]
                        spec[i, j, up] = 0
            occ[i, j] = np.uint8(s)


@njit(cache=True)
def _collide_colour(occ, spec, solid, members, start, size, u):
    """The collisions of an immiscible gas of two colours (species 1 and 2; Rothman &
    Keller 1988): among the states of the class of a node, and the ways of colouring their
    particles with as many of colour 2, the one of largest work ``q · f`` of the flux of
    colour ``q = Σ e_c (r_c - b_c)`` against the field ``f = Σ_c e_c (R - B)(x + e_c)`` of the
    neighbours (ties drawn at random)."""
    nx, ny = occ.shape
    field = np.zeros((nx, ny))  # red minus blue at each node
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            for c in range(7):
                if (s >> c) & 1:
                    field[i, j] += 1.0 if spec[i, j, c] == 2 else -1.0
    ex = np.empty(6)
    ey = np.empty(6)
    for c in range(6):
        ex[c] = 0.5 * EX[c]
        ey[c] = 0.8660254037844386 * EY[c]
    value = np.empty(7)
    order = np.empty(7, np.int64)
    cand = np.empty(128, np.int64)
    for i in range(nx):
        for j in range(ny):
            s = occ[i, j]
            if s == 0 or solid[i, j]:
                continue
            fx = 0.0
            fy = 0.0
            for c in range(6):
                di = DI_ODD[c] if j & 1 else DI_EVEN[c]
                v = field[(i + di) % nx, (j + DJ[c]) % ny]
                fx += ex[c] * v
                fy += ey[c] * v
            red = 0
            for c in range(7):
                if (s >> c) & 1 and spec[i, j, c] == 2:
                    red += 1
            best = -1e300
            ties = 0
            for t in range(size[s]):
                m = members[start[s] + t]
                n = 0
                total = 0.0
                for c in range(7):
                    if (m >> c) & 1:
                        value[n] = ex[c] * fx + ey[c] * fy if c < 6 else 0.0
                        order[n] = c
                        total += value[n]
                        n += 1
                # the red ones on the channels of largest value
                for a in range(n):
                    for b in range(a + 1, n):
                        if value[b] > value[a]:
                            value[a], value[b] = value[b], value[a]
                            order[a], order[b] = order[b], order[a]
                top = 0.0
                for a in range(red):
                    top += value[a]
                score = 2.0 * top - total
                if score > best + 1e-12:
                    best, ties = score, 0
                if score > best - 1e-12:
                    cand[ties] = m
                    ties += 1
            chosen = cand[min(int(u[i, j, 0] * ties), ties - 1)]
            n = 0
            for c in range(7):
                if (chosen >> c) & 1:
                    value[n] = ex[c] * fx + ey[c] * fy if c < 6 else 0.0
                    order[n] = c
                    n += 1
            for a in range(n):
                for b in range(a + 1, n):
                    if value[b] > value[a]:
                        value[a], value[b] = value[b], value[a]
                        order[a], order[b] = order[b], order[a]
            spec[i, j, :] = 0
            for a in range(n):
                spec[i, j, order[a]] = 2 if a < red else 1
            occ[i, j] = chosen


@njit(cache=True)
def _solidify(occ, spec, solid, colour, chance, u):
    """Droplet particles (colour 2) pointing at the substrate or at the solid solidify with
    the probability ``chance[i, j]`` of their node: the node joins the solid."""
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
                di = DI_ODD[c] if j & 1 else DI_EVEN[c]
                if solid[(i + di) % nx, (j + DJ[c]) % ny] == 1 and u[i, j, c] < chance[i, j]:
                    joined[i, j] = 1
                    break
    for i in range(nx):
        for j in range(ny):
            if joined[i, j]:
                solid[i, j] = 1
                colour[i, j] = 1
                occ[i, j] = 0
                spec[i, j, :] = 0


def simulate(mode: str, shape, rng: np.random.Generator, *, steps: int, density: float,
             species: int = 3, rounds: int = 3, creation=SCHLOGL_CREATION,
             annihilation=SCHLOGL_ANNIHILATION, change=(0.0, 0.1, 0.05),
             rule: str = "A", sticking: float = 1.0, suspension: float = 0.15,
             seeds=None, disintegration=0.0, germination: float = 0.0,
             deflection: float = 0.0, plate: bool = False, colours: int = 1,
             affinities=None, scatterers: float = 0.0, droplets: int = 3,
             droplet_radius: float = 8.0, solidification=(0.01, 0.8, 0.2),
             immiscible: bool = True, full: bool = False):  # fmt: skip
    """Run a lattice gas of ``shape = (nx, ny)`` nodes (``ny`` even, periodic) from
    ``density`` particles per node on average, the channels filled independently: the
    occupation bits, species of each channel and solid nodes (the aggregate) after
    ``steps`` cycles; with ``full``, also the colour of each solid node and whether it is
    fixed (a seed or the plate).

    Options (§16.5.5–16.5.6): ``disintegration``, the probability ``p-`` that a node of the
    aggregate with a free neighbour leaves it in a cycle (one per colour, or one for all);
    ``germination``, the probability that a free node becomes a new seed in a cycle;
    ``deflection``, the probability that a particle of the suspension (of the droplets)
    moving up is turned down in a cycle; ``plate``, a cold plate closing the bottom row and
    an inert wall the top one; ``colours`` of the suspension and ``affinities``, the
    probabilities ``p_ij`` that a particle of colour ``i`` sticks to the aggregate of colour
    ``j`` (default: ``sticking`` for all); ``scatterers``, the fraction of nodes reversing the
    velocities; and the ``coating`` mode: ``droplets`` of radius ``droplet_radius`` (nodes)
    in a carrier gas, deflected onto the substrate, solidifying with the probabilities
    ``solidification = (low, high, share of high)`` of their nodes (``immiscible=False``: the
    collisions of a plain gas, whose droplets dissolve)."""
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
    colours = int(colours)
    if mode == "decomposition":
        spec[filled] = 1 + rng.integers(0, species, int(filled.sum()))
    elif mode == "aggregation":
        kind = rng.random(int(filled.sum()))
        spec[filled] = np.where(kind < suspension,
                                2 + np.minimum((kind / suspension * colours).astype(int),
                                               colours - 1), 1)  # fmt: skip
    else:
        spec[filled] = 1
    solid = np.zeros((nx, ny), np.uint8)
    colour = np.zeros((nx, ny), np.uint8)
    fixed = np.zeros((nx, ny), np.uint8)
    if mode == "aggregation":
        if seeds is None and not plate:
            seeds = [(nx // 2, ny // 2)]
        for k, (i, j) in enumerate(seeds or []):
            solid[i % nx, j % ny] = 1
            colour[i % nx, j % ny] = 1 + k % colours
            fixed[i % nx, j % ny] = 1
    if mode == "coating":
        plate = True
        yy = (np.arange(ny) * math.sqrt(3.0) / 2.0)[None, :]
        xx = np.arange(nx)[:, None] + 0.5 * (np.arange(ny) % 2)[None, :]
        drop = np.zeros((nx, ny), bool)
        height = ny * math.sqrt(3.0) / 2.0
        for _ in range(int(droplets)):
            cx = rng.random() * nx
            cy = (0.45 + 0.45 * rng.random()) * height
            dx = (xx - cx + 0.5 * nx) % nx - 0.5 * nx
            drop |= dx**2 + (yy - cy) ** 2 <= droplet_radius**2
        spec[filled & drop[:, :, None]] = 2
    if plate:
        solid[:, 0] = 1
        colour[:, 0] = 1
        fixed[:, 0] = 1
        solid[:, ny - 1] = 2  # an inert wall: the field closed above
    for arr in (occ, spec):
        arr[solid > 0] = 0
    scatter = (rng.random((nx, ny)) < scatterers).astype(np.uint8) if scatterers > 0 else (
        np.zeros((nx, ny), np.uint8))  # fmt: skip
    scatter[solid > 0] = 0
    creation = np.asarray(creation, dtype=float)
    annihilation = np.asarray(annihilation, dtype=float)
    change = np.asarray(change, dtype=float)
    code = {"A": 0, "B": 1, "C": 2}[rule]
    affinity = (np.full((colours, colours), float(sticking)) if affinities is None
                else np.asarray(affinities, dtype=float).reshape(colours, colours))  # fmt: skip
    leave = np.broadcast_to(np.asarray(disintegration, dtype=float), (colours,)).copy()
    chance = None
    if mode == "coating":
        low, high, share = (float(v) for v in solidification)
        chance = np.where(rng.random((nx, ny)) < share, high, low)
    new_occ, new_spec = np.empty_like(occ), np.empty_like(spec)
    for _ in range(int(steps)):
        _propagate(occ, spec, solid, new_occ, new_spec)
        occ, new_occ = new_occ, occ
        spec, new_spec = new_spec, spec
        if mode == "coating" and immiscible:
            _collide_colour(occ, spec, solid, members, start, size, rng.random((nx, ny, 1)))
        else:
            _collide(occ, spec, solid, members, start, size, rng.random((nx, ny, 7)), scatter)
        if deflection > 0.0:
            _deflect(occ, spec, solid, float(deflection), 2, rng.random((nx, ny, 2)))
        if mode == "schlogl":
            for _ in range(int(rounds)):
                _schlogl(occ, spec, creation, annihilation, rng.random((nx, ny, 2)))
        elif mode == "decomposition":
            for _ in range(int(rounds)):
                _decompose(occ, spec, int(species), change, rng.random((nx, ny, 7)))
        elif mode == "aggregation":
            _aggregate(occ, spec, solid, colour, code, affinity, rng.random((nx, ny, 7)))
            if np.any(leave > 0.0):
                _disintegrate(occ, spec, solid, colour, fixed, leave, rng.random((nx, ny, 2)))
            if germination > 0.0:
                new = (solid == 0) & (rng.random((nx, ny)) < germination)
                solid[new] = 1
                colour[new] = 1 + rng.integers(0, colours, int(new.sum()))
                fixed[new] = 1
                occ[new] = 0
                spec[new] = 0
        elif mode == "coating":
            _solidify(occ, spec, solid, colour, chance, rng.random((nx, ny, 7)))
    if full:
        return occ, spec, solid, colour, fixed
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
