"""Langevin dynamics of rigid patchy tiles in the plane: the coarse-grained model of
Lin et al. (2026) for the self-assembly of square DNA-origami tiles.

A tile is a rigid body of beads of diameter ``σ = 1`` and mass ``m = 1``: a core of 3 x 3
beads at spacing ``σ`` (its edges at ``±3/2`` from its centre), and patch beads at up to
twelve sites, three per edge. The sites are read clockwise around the tile (``x`` to the
right, ``y`` up), edge after edge from the top one (:data:`NORMALS`); on an edge of outward
normal ``n`` the tangent ``t`` is ``n`` turned by -90 degrees, and its sites lie at ``(1 + p)
n + s t`` for ``s = -1, 0, 1`` in that order (:func:`tile_beads`): a patch protrudes ``d = p
σ`` beyond the edge (its centre on the edge at ``p = 1/2``), ``p`` the protrusion ratio.

Beads of different tiles interact (nothing within a tile): two patch beads by the
Lennard-Jones potential truncated at ``r_c = 2.5 σ`` and shifted to zero there (Lin et al.
2026, eq. 5), the other pairs by its repulsive part, the potential of Weeks, Chandler &
Andersen (1971; eq. 6), both of energy ``ε``. The forces on the beads of a tile add up to its
force and torque; pairs are found in cells at least ``r_c`` wide (beads of the periodic box,
minimum images).

The tiles move by Langevin dynamics of their centres and angles, integrated by the BAOAB
splitting of Leimkuhler & Matthews (2013): half kicks of the forces (B), half drifts (A),
the exact Ornstein-Uhlenbeck step of the friction and noise (O) of damping time ``1/γ`` at the
temperature of the step, in the middle; the same friction on the rotation. With ``γ = 0`` it
is the velocity Verlet scheme, which keeps the energy. The temperature follows the schedule
of the paper: ``T_0`` for ``n_0`` steps, then linear to ``T_1`` over ``n_1`` steps and to
``T_2`` over ``n_2``. Units: ``σ``, ``m`` and the energy ``ε_0`` of the repulsion, so that
``τ = σ sqrt(m / ε_0)`` and ``k_B T`` is counted in ``ε_0``.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit

#: Outward normals of the four edges, in clockwise order from the top edge
NORMALS = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])
#: Sites per edge, and in all
SITES_PER_EDGE = 3
SITES = 4 * SITES_PER_EDGE
#: Diameter (and range unit) of the beads
SIGMA = 1.0
#: Cutoff of the attraction between patches (Lin et al. 2026)
CUTOFF = 2.5
#: Range of the repulsion (the minimum of the Lennard-Jones potential)
WCA_RANGE = 2.0 ** (1.0 / 6.0)
#: Skin of the Verlet lists: they are rebuilt when a bead may have moved half of it
SKIN = 1.0


def site_positions(protrusion: float) -> np.ndarray:
    """The twelve sites of the patches in the frame of the tile (12 x 2), in the order of
    the bits of a design (clockwise from the first site of the top edge)."""
    p = float(protrusion)
    out = np.empty((SITES, 2))
    for e, n in enumerate(NORMALS):
        t = np.array([n[1], -n[0]])  # n turned by -90 degrees
        for k, s in enumerate((-1.0, 0.0, 1.0)):
            out[SITES_PER_EDGE * e + k] = (1.0 + p) * n + s * t
    return out


def core_positions() -> np.ndarray:
    """The nine beads of the core of a tile in its frame (9 x 2)."""
    return np.array([[i, j] for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0.0, 1.0)])


def tile_beads(bits, protrusion: float) -> tuple[np.ndarray, np.ndarray]:
    """The beads of a tile in its frame: positions (n x 2), the core first, then its patches
    in the order of the sites; and whether each is a patch."""
    bits = np.asarray(bits, dtype=bool).reshape(SITES)
    patches = site_positions(protrusion)[bits]
    offsets = np.vstack([core_positions(), patches])
    is_patch = np.zeros(len(offsets), dtype=np.bool_)
    is_patch[9:] = True
    return np.ascontiguousarray(offsets), is_patch


@njit(cache=True, inline="always")
def _image(d, length):
    return d - length * math.floor(d / length + 0.5)


@njit(cache=True)
def _beads(pos, ang, off, lx, ly, bead, arm):
    """World positions of the beads (in the box) and their arms from the centres of their
    tiles; bead ``i * nb + k`` is the bead ``k`` of the tile ``i``."""
    nb = off.shape[0]
    for i in range(pos.shape[0]):
        c, s = math.cos(ang[i]), math.sin(ang[i])
        for k in range(nb):
            ax = c * off[k, 0] - s * off[k, 1]
            ay = s * off[k, 0] + c * off[k, 1]
            j = i * nb + k
            arm[j, 0], arm[j, 1] = ax, ay
            x, y = pos[i, 0] + ax, pos[i, 1] + ay
            x -= lx * math.floor(x / lx)
            y -= ly * math.floor(y / ly)
            if x >= lx:
                x = 0.0
            if y >= ly:
                y = 0.0
            bead[j, 0], bead[j, 1] = x, y


@njit(cache=True)
def _cells(bead, members, width_x, width_y, ncx, ncy, head, nxt):
    """Linked lists of the beads ``members`` in the cells of a grid of ``ncx x ncy``."""
    for c in range(ncx * ncy):
        head[c] = -1
    for m in range(members.shape[0]):
        a = members[m]
        cx = min(int(bead[a, 0] / width_x), ncx - 1)
        cy = min(int(bead[a, 1] / width_y), ncy - 1)
        c = cx * ncy + cy
        nxt[a] = head[c]
        head[c] = a


@njit(cache=True)
def _near(bead, owner, members, mask, nb, lx, ly, reach, head, nxt, out):
    """The pairs ``(a, b)``, ``a < b``, of beads of ``members`` of different tiles within
    ``reach`` (minimum images) whose beads both have ``mask`` (by their index in their
    tile), found in cells at least ``reach`` wide; written into ``out`` as long as it has
    room. Returns their number (more than the rows of ``out``: call again with more)."""
    r2 = reach * reach
    count = 0
    room = out.shape[0]
    ncx = int(lx / reach)
    ncy = int(ly / reach)
    m = members.shape[0]
    if ncx < 3 or ncy < 3:  # a small box: every pair
        for ia in range(m):
            a = members[ia]
            for ib in range(ia + 1, m):
                b = members[ib]
                if owner[a] == owner[b] or not (mask[a % nb] and mask[b % nb]):
                    continue
                dx = _image(bead[a, 0] - bead[b, 0], lx)
                dy = _image(bead[a, 1] - bead[b, 1], ly)
                if dx * dx + dy * dy < r2:
                    if count < room:
                        out[count, 0], out[count, 1] = min(a, b), max(a, b)
                    count += 1
        return count
    _cells(bead, members, lx / ncx, ly / ncy, ncx, ncy, head, nxt)
    for cx in range(ncx):
        for cy in range(ncy):
            a = head[cx * ncy + cy]
            while a >= 0:
                if mask[a % nb]:
                    for ox in range(-1, 2):
                        for oy in range(-1, 2):
                            b = head[((cx + ox) % ncx) * ncy + (cy + oy) % ncy]
                            while b >= 0:
                                if b > a and owner[a] != owner[b] and mask[b % nb]:
                                    dx = _image(bead[a, 0] - bead[b, 0], lx)
                                    dy = _image(bead[a, 1] - bead[b, 1], ly)
                                    if dx * dx + dy * dy < r2:
                                        if count < room:
                                            out[count, 0], out[count, 1] = a, b
                                        count += 1
                                b = nxt[b]
                a = nxt[a]
    return count


@njit(cache=True)
def _filled(bead, owner, members, mask, nb, lx, ly, reach, head, nxt, out):
    """The pairs of :func:`_near` in ``out``, or in a larger array if it lacks room:
    returns the array and the number of pairs."""
    count = _near(bead, owner, members, mask, nb, lx, ly, reach, head, nxt, out)
    if count > out.shape[0]:
        out = np.empty((count + count // 2 + 16, 2), dtype=np.int64)
        _near(bead, owner, members, mask, nb, lx, ly, reach, head, nxt, out)
    return out, count


@njit(cache=True)
def _lists(bead, owner, is_patch, n, lx, ly, rc, skin, head, nxt, rep, att):
    """The Verlet lists of the pairs of beads of different tiles: every pair within the
    range of the repulsion plus ``skin`` (two patches among them are skipped by the forces),
    and the pairs of patches within the cutoff plus ``skin``; in the buffers ``rep`` and
    ``att`` (or larger ones). Returns the buffers and their numbers of pairs."""
    nb = is_patch.shape[0]
    every = np.arange(n * nb)
    anything = np.ones(nb, dtype=np.bool_)
    rep, n_rep = _filled(bead, owner, every, anything, nb, lx, ly, WCA_RANGE + skin, head, nxt,
                         rep)  # fmt: skip
    n_patch = 0
    for k in range(nb):
        if is_patch[k]:
            n_patch += 1
    if n_patch == 0:
        return rep, n_rep, att, 0
    patches = np.empty(n * n_patch, dtype=np.int64)
    q = 0
    for i in range(n):
        for k in range(nb):
            if is_patch[k]:
                patches[q] = i * nb + k
                q += 1
    att, n_att = _filled(bead, owner, patches, is_patch, nb, lx, ly, rc + skin, head, nxt, att)
    return rep, n_rep, att, n_att


@njit(cache=True)
def _pair_forces(bead, arm, owner, is_patch, repulsive, n_rep, attractive, n_att, lx, ly, eps,
                 rc, force, torque):  # fmt: skip
    """The forces and torques of the pairs of the lists on the tiles, and their energy."""
    nb = is_patch.shape[0]
    for i in range(force.shape[0]):
        force[i, 0] = 0.0
        force[i, 1] = 0.0
        torque[i] = 0.0
    energy = 0.0
    for k in range(n_rep):
        a, b = repulsive[k, 0], repulsive[k, 1]
        if is_patch[a % nb] and is_patch[b % nb]:
            continue
        dx = _image(bead[a, 0] - bead[b, 0], lx)
        dy = _image(bead[a, 1] - bead[b, 1], ly)
        r2 = dx * dx + dy * dy
        if r2 >= 1.2599210498948732:  # 2^(1/3): beyond the range of the repulsion
            continue
        i6 = 1.0 / (r2 * r2 * r2)
        energy += 4.0 * (i6 * i6 - i6) + 1.0
        f = 24.0 * (2.0 * i6 * i6 - i6) / r2
        _add(a, b, f * dx, f * dy, arm, owner, force, torque)
    rc2 = rc * rc
    i6c = 1.0 / (rc2 * rc2 * rc2)
    shift = 4.0 * eps * (i6c * i6c - i6c)
    for k in range(n_att):
        a, b = attractive[k, 0], attractive[k, 1]
        dx = _image(bead[a, 0] - bead[b, 0], lx)
        dy = _image(bead[a, 1] - bead[b, 1], ly)
        r2 = dx * dx + dy * dy
        if r2 >= rc2:
            continue
        i6 = 1.0 / (r2 * r2 * r2)
        energy += 4.0 * eps * (i6 * i6 - i6) - shift
        f = 24.0 * eps * (2.0 * i6 * i6 - i6) / r2
        _add(a, b, f * dx, f * dy, arm, owner, force, torque)
    return energy


@njit(cache=True, inline="always")
def _add(a, b, fx, fy, arm, owner, force, torque):
    """The force (fx, fy) on the bead a, and its opposite on b, added to their tiles."""
    ta, tb = owner[a], owner[b]
    force[ta, 0] += fx
    force[ta, 1] += fy
    force[tb, 0] -= fx
    force[tb, 1] -= fy
    torque[ta] += arm[a, 0] * fy - arm[a, 1] * fx
    torque[tb] -= arm[b, 0] * fy - arm[b, 1] * fx


def _owners(n: int, nb: int) -> np.ndarray:
    return np.repeat(np.arange(n, dtype=np.int64), nb)


def _workspace(n: int, nb: int, lx: float, ly: float):
    cells = max(1, int(lx / WCA_RANGE)) * max(1, int(ly / WCA_RANGE))
    return (np.empty((n * nb, 2)), np.empty((n * nb, 2)), np.empty(cells, dtype=np.int64),
            np.empty(n * nb, dtype=np.int64), np.empty((n, 2)), np.empty(n))  # fmt: skip


def forces(pos, ang, offsets, is_patch, box, epsilon: float = 1.0, cutoff: float = CUTOFF):
    """The forces (n x 2) and torques (n) on tiles at ``pos`` (n x 2, in the periodic box of
    lengths ``box``) turned by ``ang``, and the potential energy."""
    pos = np.ascontiguousarray(pos, dtype=float).reshape(-1, 2)
    ang = np.ascontiguousarray(ang, dtype=float).reshape(-1)
    off = np.ascontiguousarray(offsets, dtype=float).reshape(-1, 2)
    patch = np.ascontiguousarray(is_patch, dtype=np.bool_).reshape(-1)
    lx, ly = (float(v) for v in box)
    n, nb = len(pos), len(off)
    bead, arm, head, nxt, f, t = _workspace(n, nb, lx, ly)
    owner = _owners(n, nb)
    _beads(pos, ang, off, lx, ly, bead, arm)
    empty = np.empty((0, 2), dtype=np.int64)
    rep, n_rep, att, n_att = _lists(bead, owner, patch, n, lx, ly, float(cutoff), 0.0, head, nxt,
                                    empty, empty)  # fmt: skip
    e = _pair_forces(bead, arm, owner, patch, rep, n_rep, att, n_att, lx, ly, float(epsilon),
                     float(cutoff), f, t)  # fmt: skip
    return f, t, float(e)


@njit(cache=True)
def _temperature(k, n0, n1, n2, t0, t1, t2):
    """The temperature at the step ``k`` of the schedule."""
    if k < n0:
        return t0
    k -= n0
    if k < n1:
        return t0 + (t1 - t0) * (k + 1.0) / n1
    k -= n1
    if k < n2:
        return t1 + (t2 - t1) * (k + 1.0) / n2
    return t2


@njit(cache=True)
def _seed(seed):
    np.random.seed(seed)  # noqa: NPY002 (the generator of Numba)


@njit(cache=True)
def _run(pos, ang, vel, omega, off, is_patch, lx, ly, eps, rc, mass, inertia, dt, gamma,
         n0, n1, n2, t0, t1, t2, every, skin, energies, kinetic, rotational):  # fmt: skip
    """BAOAB steps of the schedule, with Verlet lists rebuilt when a bead may have moved
    by half the ``skin``; every ``every`` steps, the potential energy and the translational
    and rotational kinetic energies (per tile) are recorded. Returns the final potential
    energy and the number of rebuilds."""
    n = pos.shape[0]
    nb = off.shape[0]
    cells = max(1, int(lx / WCA_RANGE)) * max(1, int(ly / WCA_RANGE))
    bead = np.empty((n * nb, 2))
    arm = np.empty((n * nb, 2))
    head = np.empty(cells, dtype=np.int64)
    nxt = np.empty(n * nb, dtype=np.int64)
    force = np.empty((n, 2))
    torque = np.empty(n)
    owner = np.empty(n * nb, dtype=np.int64)
    for j in range(n * nb):
        owner[j] = j // nb
    radius = 0.0
    for k in range(nb):
        radius = max(radius, math.hypot(off[k, 0], off[k, 1]))
    ref = pos.copy()
    ref_ang = ang.copy()
    _beads(pos, ang, off, lx, ly, bead, arm)
    rep = np.empty((8 * n * nb, 2), dtype=np.int64)
    att = np.empty((8 * n * nb, 2), dtype=np.int64)
    rep, n_rep, att, n_att = _lists(bead, owner, is_patch, n, lx, ly, rc, skin, head, nxt, rep,
                                    att)  # fmt: skip
    rebuilds = 1
    energy = _pair_forces(bead, arm, owner, is_patch, rep, n_rep, att, n_att, lx, ly, eps, rc,
                          force, torque)  # fmt: skip
    c = math.exp(-gamma * dt)
    noise = math.sqrt(max(0.0, 1.0 - c * c))
    steps = n0 + n1 + n2
    h = 0.5 * dt
    record = 0
    for k in range(steps):
        temp = _temperature(k, n0, n1, n2, t0, t1, t2)
        sv = noise * math.sqrt(max(temp, 0.0) / mass)
        sw = noise * math.sqrt(max(temp, 0.0) / inertia)
        moved = 0.0
        for i in range(n):
            vel[i, 0] += h * force[i, 0] / mass
            vel[i, 1] += h * force[i, 1] / mass
            omega[i] += h * torque[i] / inertia
            pos[i, 0] += h * vel[i, 0]
            pos[i, 1] += h * vel[i, 1]
            ang[i] += h * omega[i]
            if gamma > 0.0:
                vel[i, 0] = c * vel[i, 0] + sv * np.random.normal()  # noqa: NPY002
                vel[i, 1] = c * vel[i, 1] + sv * np.random.normal()  # noqa: NPY002
                omega[i] = c * omega[i] + sw * np.random.normal()  # noqa: NPY002
            pos[i, 0] += h * vel[i, 0]
            pos[i, 1] += h * vel[i, 1]
            ang[i] += h * omega[i]
            pos[i, 0] -= lx * math.floor(pos[i, 0] / lx)
            pos[i, 1] -= ly * math.floor(pos[i, 1] / ly)
            ang[i] -= 2.0 * math.pi * math.floor(ang[i] / (2.0 * math.pi) + 0.5)
            dx = _image(pos[i, 0] - ref[i, 0], lx)
            dy = _image(pos[i, 1] - ref[i, 1], ly)
            da = ang[i] - ref_ang[i]
            da -= 2.0 * math.pi * math.floor(da / (2.0 * math.pi) + 0.5)
            moved = max(moved, math.hypot(dx, dy) + radius * abs(da))
        _beads(pos, ang, off, lx, ly, bead, arm)
        if 2.0 * moved >= skin:
            rep, n_rep, att, n_att = _lists(bead, owner, is_patch, n, lx, ly, rc, skin, head, nxt,
                                            rep, att)  # fmt: skip
            rebuilds += 1
            for i in range(n):
                ref[i, 0], ref[i, 1], ref_ang[i] = pos[i, 0], pos[i, 1], ang[i]
        energy = _pair_forces(bead, arm, owner, is_patch, rep, n_rep, att, n_att, lx, ly, eps, rc,
                              force, torque)  # fmt: skip
        for i in range(n):
            vel[i, 0] += h * force[i, 0] / mass
            vel[i, 1] += h * force[i, 1] / mass
            omega[i] += h * torque[i] / inertia
        if every > 0 and (k + 1) % every == 0 and record < energies.shape[0]:
            et = 0.0
            er = 0.0
            for i in range(n):
                et += 0.5 * mass * (vel[i, 0] ** 2 + vel[i, 1] ** 2)
                er += 0.5 * inertia * omega[i] ** 2
            energies[record] = energy / n
            kinetic[record] = et / n
            rotational[record] = er / n
            record += 1
    return energy, rebuilds


@njit(cache=True)
def _place(n, off, lx, ly, gap, tries):
    """Random positions and angles of ``n`` tiles whose beads keep ``gap`` apart (centres
    uniform in the box, angles uniform); -1 in the first row if a tile found no room."""
    nb = off.shape[0]
    pos = np.zeros((n, 2))
    ang = np.zeros(n)
    bound = 0.0
    for k in range(nb):
        bound = max(bound, math.hypot(off[k, 0], off[k, 1]))
    far = 2.0 * bound + gap
    g2 = gap * gap
    world = np.empty((n, nb, 2))
    for i in range(n):
        placed = False
        for _ in range(tries):
            x = np.random.random() * lx  # noqa: NPY002
            y = np.random.random() * ly  # noqa: NPY002
            a = (2.0 * np.random.random() - 1.0) * math.pi  # noqa: NPY002
            c, s = math.cos(a), math.sin(a)
            for k in range(nb):
                world[i, k, 0] = x + c * off[k, 0] - s * off[k, 1]
                world[i, k, 1] = y + s * off[k, 0] + c * off[k, 1]
            ok = True
            for j in range(i):
                if abs(_image(x - pos[j, 0], lx)) > far or abs(_image(y - pos[j, 1], ly)) > far:
                    continue
                for k in range(nb):
                    for q in range(nb):
                        dx = _image(world[i, k, 0] - world[j, q, 0], lx)
                        dy = _image(world[i, k, 1] - world[j, q, 1], ly)
                        if dx * dx + dy * dy < g2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                pos[i, 0], pos[i, 1], ang[i] = x, y, a
                placed = True
                break
        if not placed:
            pos[0, 0] = -1.0
            return pos, ang
    return pos, ang


def rigid_body(offsets) -> tuple[float, float]:
    """The mass and moment of inertia of a tile of unit beads at ``offsets``."""
    off = np.asarray(offsets, dtype=float).reshape(-1, 2)
    return float(len(off)), float(np.sum(off * off))


def simulate(offsets, is_patch, n_tiles: int, box, *, steps=(10_000, 10_000, 100_000),
             temperatures=(1.0, 0.3, 0.0), epsilon: float = 1.0, timestep: float = 0.01,
             damping: float = 100.0, seed: int = 0, record: int = 0,
             start=None) -> dict:  # fmt: skip
    """Langevin dynamics of ``n_tiles`` tiles of beads ``offsets`` in a periodic box of
    lengths ``box``, along the schedule ``steps`` (``n_0, n_1, n_2``) and ``temperatures``
    (``T_0, T_1, T_2``). The tiles start at random positions and angles, their beads at least
    ``σ`` apart, with velocities drawn at ``T_0``; or from ``start``: their positions and
    angles, and the velocities and angular velocities to go on from. ``damping`` is the time
    ``1/γ`` of the friction (0 or inf: none, the energy is kept). With ``record`` > 0, the
    potential, translational and rotational energies per tile are kept every ``record``
    steps. Returns the final positions (in the box), angles, velocities, angular velocities,
    the potential energy, the records and the number of rebuilds of the Verlet lists."""
    off = np.ascontiguousarray(offsets, dtype=float).reshape(-1, 2)
    patch = np.ascontiguousarray(is_patch, dtype=np.bool_).reshape(-1)
    lx, ly = (float(v) for v in box)
    n = int(n_tiles)
    if n < 1:
        raise ValueError("patchy tiles: at least one tile")
    if min(lx, ly) <= 2.0 * CUTOFF:
        raise ValueError(f"patchy tiles: a box wider than {2.0 * CUTOFF} (twice the cutoff)")
    n0, n1, n2 = (int(v) for v in steps)
    if min(n0, n1, n2) < 0:
        raise ValueError("patchy tiles: steps of the schedule must not be negative")
    t0, t1, t2 = (float(v) for v in temperatures)
    if min(t0, t1, t2) < 0.0:
        raise ValueError("patchy tiles: temperatures must not be negative")
    _seed(int(seed) % (2**31 - 1))
    if start is None:
        pos, ang = _place(n, off, lx, ly, SIGMA, 2000)
        if pos[0, 0] < 0.0:
            raise ValueError("patchy tiles: no room for the tiles in the box (a lower density)")
    else:
        pos = np.ascontiguousarray(start[0], dtype=float).reshape(n, 2).copy()
        ang = np.ascontiguousarray(start[1], dtype=float).reshape(n).copy()
    mass, inertia = rigid_body(off)
    rng = np.random.default_rng(int(seed))
    if start is not None and len(start) == 4:
        vel = np.ascontiguousarray(start[2], dtype=float).reshape(n, 2).copy()
        omega = np.ascontiguousarray(start[3], dtype=float).reshape(n).copy()
    else:
        vel = rng.normal(0.0, math.sqrt(t0 / mass), (n, 2))
        vel -= vel.mean(axis=0) if n > 1 else 0.0
        omega = rng.normal(0.0, math.sqrt(t0 / inertia), n)
    gamma = 0.0 if not damping or not math.isfinite(damping) else 1.0 / float(damping)
    every = int(record)
    count = (n0 + n1 + n2) // every if every > 0 else 0
    energies, kinetic, rotational = np.zeros(count), np.zeros(count), np.zeros(count)
    energy, rebuilds = _run(pos, ang, vel, omega, off, patch, lx, ly, float(epsilon), CUTOFF,
                            mass, inertia, float(timestep), gamma, n0, n1, n2, t0, t1, t2,
                            every, SKIN, energies, kinetic, rotational)  # fmt: skip
    return {"positions": pos, "angles": ang, "velocities": vel, "angular_velocities": omega,
            "energy": float(energy), "potential": energies, "translational": kinetic,
            "rotational": rotational, "mass": mass, "inertia": inertia,
            "rebuilds": int(rebuilds)}  # fmt: skip
