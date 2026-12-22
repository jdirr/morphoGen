"""Dense packings of spheres by the force-biased algorithm of Mościński and Bargieł
(Mościński, Bargieł, Rycerz & Jacobs 1989; Bargieł & Mościński 1991), for any law of the
diameters, as given by Bezrukov, Bargieł & Stoyan (2002, Eqs. 1-5).

The ``N`` spheres of relative diameters ``δ_i`` (lengths in units of the smallest outer
diameter at the start, so that the smallest ``δ_i`` is 1) are placed at random in a
periodic box, where they overlap. Each carries two diameters: an inner one ``δ_i d_in``,
the largest that leaves no overlap (``d_in`` the least ``|x_i - x_j| / σ_ij`` over the
pairs, ``σ_ij = (δ_i + δ_j) / 2``), and an outer one ``δ_i d_out``, ``d_out = 1`` at the
start, where the outer spheres fill the nominal fraction ``V_nom`` (Eq. 1). Each step:

* pushes apart the spheres whose outer spheres overlap (Eqs. 2-4): the force
  ``F_ij = ρ p_ij (x_j - x_i) / |x_j - x_i|`` of the potential
  ``p_ij = D_i D_j (|x_i - x_j|² / (D_i + D_j)²/4 - 1)`` (``D_i = δ_i d_out`` the outer
  diameters; ``|x_i - x_j|² - D²`` for equal spheres) moves each sphere by
  ``Σ_j F_ij / (2 δ_i)``, all together: the large spheres move less than the small ones;
* shrinks the outer diameters (Eq. 5), ``d_out -= (1/2)^k / (2 τ)``, ``k`` the integer
  part of ``-log10(V_nom - V_act)``, ``V_act = V_nom d_in³`` the fraction of the inner
  spheres: the contraction slows down by halves as the inner spheres come within a tenth,
  a hundredth... of the nominal fraction.

The packing ends when ``d_in >= d_out``: the inner spheres keep the proportions of the
``δ_i`` and do not overlap. The contraction rate ``τ`` sets the final density: the slower
the contraction (the larger ``τ``), the denser the packing (Bezrukov et al. 2002, Fig. 3:
about 0.64 for equal spheres after a thousand steps, 0.70 after hundreds of thousands).

Each pair is found once, from its larger sphere, in linked cells of about the median
outer diameter: the larger sphere searches the cells within its outer diameter (the
farthest a smaller sphere can overlap it), so that wide laws of the diameters cost little.
"""

from __future__ import annotations

import math

import numpy as np

from morphogen._jit import njit

#: Statuses of a run: the outer spheres stopped overlapping (``d_in >= d_out``), the inner
#: spheres reached the target, or the steps ran out.
CONTACT, TARGET, STEPS = 1, 2, 0


@njit(cache=True)
def _bin(pos, cell_n, cell_h, head, nxt):
    """Linked cells: ``head[c]`` the last sphere of cell ``c``, ``nxt[s]`` the one before."""
    head[:] = -1
    for s in range(pos.shape[0]):
        ci = min(int(pos[s, 0] / cell_h[0]), cell_n[0] - 1)
        cj = min(int(pos[s, 1] / cell_h[1]), cell_n[1] - 1)
        ck = min(int(pos[s, 2] / cell_h[2]), cell_n[2] - 1)
        c = (ci * cell_n[1] + cj) * cell_n[2] + ck
        nxt[s] = head[c]
        head[c] = s


@njit(cache=True, inline="always")
def _image(d, length):
    return d - length * math.floor(d / length + 0.5)


@njit(cache=True)
def _pairs(pos, delta, box, cell_n, cell_h, head, nxt, dout, reach, rho, disp, push):
    """Scan the pairs whose distance is below ``reach`` times their ``σ_ij``, each once
    from its larger sphere. With ``push``, add the displacements of the forces of the
    pairs whose outer spheres (factor ``dout``) overlap to ``disp`` (zeroed first).
    Returns the least ``|x_i - x_j| / σ_ij`` of the pairs scanned (``inf`` without any)
    and the number of pairs whose outer spheres overlap."""
    n = pos.shape[0]
    if push:
        disp[:] = 0.0
    best = np.inf
    count = 0
    for i in range(n):
        di = delta[i]
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        ci = min(int(x / cell_h[0]), cell_n[0] - 1)
        cj = min(int(y / cell_h[1]), cell_n[1] - 1)
        ck = min(int(z / cell_h[2]), cell_n[2] - 1)
        far = di * reach  # (δ_i + δ_j) / 2 <= δ_i for the smaller spheres
        ki = int(np.ceil(far / cell_h[0]))
        kj = int(np.ceil(far / cell_h[1]))
        kk = int(np.ceil(far / cell_h[2]))
        ni = 2 * ki + 1
        nj = 2 * kj + 1
        nk = 2 * kk + 1
        whole_i = ni >= cell_n[0]
        whole_j = nj >= cell_n[1]
        whole_k = nk >= cell_n[2]
        if whole_i:
            ni = cell_n[0]
        if whole_j:
            nj = cell_n[1]
        if whole_k:
            nk = cell_n[2]
        for a in range(ni):
            ii = a if whole_i else (ci - ki + a) % cell_n[0]
            for b in range(nj):
                jj = b if whole_j else (cj - kj + b) % cell_n[1]
                for c in range(nk):
                    kc = c if whole_k else (ck - kk + c) % cell_n[2]
                    s = head[(ii * cell_n[1] + jj) * cell_n[2] + kc]
                    while s >= 0:
                        ds = delta[s]
                        if s != i and (ds < di or (ds == di and s < i)):
                            dx = _image(pos[s, 0] - x, box[0])
                            dy = _image(pos[s, 1] - y, box[1])
                            dz = _image(pos[s, 2] - z, box[2])
                            d2 = dx * dx + dy * dy + dz * dz
                            mean = 0.5 * (di + ds)
                            lim = mean * reach
                            if d2 < lim * lim:
                                d = math.sqrt(d2)
                                ratio = d / mean
                                if ratio < best:
                                    best = ratio
                                sig = mean * dout
                                if d2 < sig * sig:
                                    count += 1
                                    if push:
                                        if d > 0.0:
                                            p = di * ds * dout * dout * (d2 / (sig * sig) - 1.0)
                                            f = rho * p / d
                                            fx, fy, fz = f * dx, f * dy, f * dz
                                        else:  # coincident centres: apart along x
                                            fx, fy, fz = -rho * sig * sig, 0.0, 0.0
                                        wi = 0.5 / di
                                        ws = 0.5 / ds
                                        disp[i, 0] += wi * fx
                                        disp[i, 1] += wi * fy
                                        disp[i, 2] += wi * fz
                                        disp[s, 0] -= ws * fx
                                        disp[s, 1] -= ws * fy
                                        disp[s, 2] -= ws * fz
                        s = nxt[s]
    return best, count


@njit(cache=True)
def force_biased_run(pos, delta, box, cell_n, cell_h, rho, tau, nominal, target, max_steps):
    """Run the algorithm from the positions ``pos`` (changed in place, in ``[0, box)``),
    ``d_out = 1`` at the start (the outer spheres of diameters ``δ_i`` fill ``nominal``).
    Stops when the outer spheres no longer overlap (status :data:`CONTACT`), when the
    inner factor reaches ``target`` (> 0; :data:`TARGET`) or after ``max_steps`` steps
    (:data:`STEPS`). Returns the number of steps, ``d_out``, the inner factor of the
    overlapping pairs (``inf`` when none overlaps: then compute it with
    :func:`least_ratio`) and the status."""
    n = pos.shape[0]
    head = np.empty(cell_n[0] * cell_n[1] * cell_n[2], dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    disp = np.zeros((n, 3))
    dout = 1.0
    din = 0.0
    steps = 0
    while True:
        _bin(pos, cell_n, cell_h, head, nxt)
        din, count = _pairs(pos, delta, box, cell_n, cell_h, head, nxt, dout, dout, rho, disp,
                            True)  # fmt: skip
        if count == 0:
            return steps, dout, np.inf, CONTACT
        if target > 0.0 and din >= target:
            return steps, dout, din, TARGET
        if steps >= max_steps:
            return steps, dout, din, STEPS
        for i in range(n):
            for a in range(3):
                v = pos[i, a] + disp[i, a]
                v -= box[a] * math.floor(v / box[a])
                if v >= box[a]:
                    v = 0.0
                pos[i, a] = v
        gap = nominal - nominal * din * din * din
        k = 0
        if gap > 0.0:
            k = int(-math.log10(gap))
            if k < 0:
                k = 0
            if k > 60:
                k = 60
        else:
            k = 60
        dout -= 0.5**k / (2.0 * tau)
        if dout <= 0.0:
            dout = 1e-300
        steps += 1


@njit(cache=True)
def least_ratio(pos, delta, box, cell_n, cell_h, reach):
    """The least ``|x_i - x_j| / σ_ij`` over the pairs closer than ``reach`` times their
    ``σ_ij`` (``inf`` without any): the inner factor of a packing."""
    n = pos.shape[0]
    head = np.empty(cell_n[0] * cell_n[1] * cell_n[2], dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    disp = np.zeros((1, 3))
    _bin(pos, cell_n, cell_h, head, nxt)
    best, _ = _pairs(pos, delta, box, cell_n, cell_h, head, nxt, 0.0, reach, 0.0, disp, False)
    return best


@njit(cache=True)
def contact_counts(pos, radii, box, cell_n, cell_h, tolerance):
    """The number of neighbours of each sphere whose surface lies within ``tolerance``
    of its own (gaps up to the tolerance, overlaps included), each pair found from its
    larger sphere in linked cells (``cell_h`` at least the tolerance)."""
    n = pos.shape[0]
    head = np.empty(cell_n[0] * cell_n[1] * cell_n[2], dtype=np.int64)
    nxt = np.empty(n, dtype=np.int64)
    _bin(pos, cell_n, cell_h, head, nxt)
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ri = radii[i]
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        ci = min(int(x / cell_h[0]), cell_n[0] - 1)
        cj = min(int(y / cell_h[1]), cell_n[1] - 1)
        ck = min(int(z / cell_h[2]), cell_n[2] - 1)
        far = 2.0 * ri + tolerance
        ki = int(np.ceil(far / cell_h[0]))
        kj = int(np.ceil(far / cell_h[1]))
        kk = int(np.ceil(far / cell_h[2]))
        ni = 2 * ki + 1
        nj = 2 * kj + 1
        nk = 2 * kk + 1
        whole_i = ni >= cell_n[0]
        whole_j = nj >= cell_n[1]
        whole_k = nk >= cell_n[2]
        if whole_i:
            ni = cell_n[0]
        if whole_j:
            nj = cell_n[1]
        if whole_k:
            nk = cell_n[2]
        for a in range(ni):
            ii = a if whole_i else (ci - ki + a) % cell_n[0]
            for b in range(nj):
                jj = b if whole_j else (cj - kj + b) % cell_n[1]
                for c in range(nk):
                    kc = c if whole_k else (ck - kk + c) % cell_n[2]
                    s = head[(ii * cell_n[1] + jj) * cell_n[2] + kc]
                    while s >= 0:
                        rs = radii[s]
                        if s != i and (rs < ri or (rs == ri and s < i)):
                            dx = _image(pos[s, 0] - x, box[0])
                            dy = _image(pos[s, 1] - y, box[1])
                            dz = _image(pos[s, 2] - z, box[2])
                            lim = ri + rs + tolerance
                            if dx * dx + dy * dy + dz * dz <= lim * lim:
                                out[i] += 1
                                out[s] += 1
                        s = nxt[s]
    return out
