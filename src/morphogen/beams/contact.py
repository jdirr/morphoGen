"""Contact and friction between beams, determined from intermediate geometries (Durville
2010, 2012, 2021).

*Proximity.* Two fibres (or a fibre and the image of another across the faces of a
periodic cell) are close where the distance between their centrelines is below ``δ_prox
= proximity (r_I + r_J)``: points along the first, each with its nearest point on the
second, and the runs of close points are the zones of proximity, pairs of intervals of the
abscissas of the two fibres.

*Intermediate geometries.* On a zone, the mean of the two portions of fibres,
``x_int(ζ) = (r_I(s_I(ζ)) + r_J(s_J(ζ))) / 2`` (the abscissas interpolated linearly
between the ends of the zone), is the support of the contact: at points ``ζ`` along it,
``spacing`` times the smallest element of the two fibres apart (two per element: the
centrelines of quadratic elements meet twice at most), the plane normal to ``x_int`` cuts
each centreline at a section (``(r(s) - x_int) · t_int = 0``, by Newton's method), and on
each section the particle of the contour farthest toward the other one (the support point
of the deformed section, an ellipse: ``ξ = ρ (g1 · d, g2 · d) / |(g1 · d, g2 · d)|``) is
the candidate to the contact: a pair of particles is a contact element.

*Normal.* The direction between the centres ``N1`` suits fibres nearly parallel, that of
the cross product of their tangents ``N2`` fibres that cross; ``N3 = (t × D) × t / |…|``
(``t`` the mean tangent, ``D`` the vector between the centres) stays normal to both
fibres when they become parallel. The normal is ``N3`` below the angle ``θ1`` between the
fibres, ``N2`` beyond ``θ2``, a linear blend between, turned toward the second fibre. The
gap is ``g = (x_J - x_I) · N``.

*Laws.* A regularized penalty: zero force for ``g >= 0``, ``k g² / (2 p_reg)`` below
``p_reg`` of penetration, ``k (|g| - p_reg / 2)`` beyond, the stiffness ``k`` of each zone
adapted after each solution so that its largest penetration is ``p_max`` (``penetration``
times the smaller radius; ``p_reg = regularization p_max``): the contact is controlled by a
depth, not by a stiffness, whatever the forces. Friction (Coulomb, regularized): the
tangential relative displacement of the particles over a step, added to the reversible
part ``g_T,rev`` of the step before, is elastic up to ``u_rev`` (``reversible`` times the
smaller radius), ``R_T = μ R_N g_T / u_rev``, and slides beyond, ``R_T = μ R_N g_T /
|g_T|``; the reversible part, stored at the end of a step in the frame of the contact with
the abscissas of its particles, is interpolated onto the elements of the next one. In
sliding, the tangent keeps the restoring term ``μ R_N / |g_T| (I - N ⊗ N)`` alone (the
adapted tangent of Durville), which damps the onset of slips.

*Algorithm.* The elements and their normals depend on the configuration through
geometric constructions without derivatives: they are fixed during the iterations of
Newton and determined again after each solution (a fixed point), the penalty adapted at the
same time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from morphogen.beams.elements import shape_functions

IDENTITY = (np.eye(3), np.zeros(3))


@dataclass
class ContactSettings:
    """The parameters of the contact (see the module): the proximity threshold relative
    to the sum of the radii, the spacing of the contact elements relative to the smallest
    element of the two fibres, the stiffness of the penalty relative to the Young's modulus
    times that spacing (about the stiffness of a line contact between elastic cylinders),
    the depth of its quadratic regularization relative to the smaller radius, the target of
    the adaptation of Durville (the largest penetration of each zone relative to the smaller
    radius; None: the stiffness kept), the coefficient of friction, the reversible slip
    relative to the smaller radius, and the angles (degrees) of the blend of the normals."""

    proximity: float = 1.25
    spacing: float = 0.5
    stiffness: float = 1.0
    regularization: float = 1e-6
    penetration: float | None = None
    friction: float = 0.0
    reversible: float = 1e-4
    angles: tuple[float, float] = (10.0, 30.0)


def _locate(t, n_el):
    """The element and the parent coordinate of the abscissas ``t`` (0 to ``n_el``)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, float(n_el))
    e = np.minimum(np.floor(t).astype(np.int64), n_el - 1)
    xi = 2.0 * (t - e) - 1.0
    return e, xi


def centreline(q_fibre: np.ndarray, t):
    """The centre ``r``, its derivative in ``t`` (the abscissa: elements 0 to ``m``) and the
    directors ``g1``, ``g2`` of a fibre at ``t``."""
    n_el = (len(q_fibre) - 1) // 2
    e, xi = _locate(t, n_el)
    n, dn = shape_functions(xi)
    nodes = 2 * e[:, None] + np.arange(3)[None, :]
    qn = q_fibre[nodes]  # (k, 3 nodes, 3 fields, 3)
    r = np.einsum("kn,knj->kj", n, qn[:, :, 0])
    dr = 2.0 * np.einsum("kn,knj->kj", dn, qn[:, :, 0])
    g1 = np.einsum("kn,knj->kj", n, qn[:, :, 1])
    g2 = np.einsum("kn,knj->kj", n, qn[:, :, 2])
    return r, dr, g1, g2


def _curve(q_fibre: np.ndarray, t: float):
    """The centre of a fibre at the abscissa ``t`` and its first two derivatives in ``t``
    (the second constant over a quadratic element)."""
    n_el = (len(q_fibre) - 1) // 2
    e, xi = _locate([t], n_el)
    n, dn = shape_functions(xi)
    x = q_fibre[2 * int(e[0]) + np.arange(3), 0]
    return n[0] @ x, 2.0 * dn[0] @ x, 4.0 * np.array([1.0, -2.0, 1.0]) @ x


@dataclass
class ContactElements:
    """The contact elements of a solution (arrays over the elements): the fibres and the
    abscissas of the two particles, their coordinates in their sections, the images (a
    rotation and a translation of the second fibre), the normals, the zones (for the
    adaptation of the penalty) and the reversible slips at the start of the step (in
    space), with the positions of the particles then."""

    fi: np.ndarray
    ti: np.ndarray
    xi_i: np.ndarray
    fj: np.ndarray
    tj: np.ndarray
    xi_j: np.ndarray
    rot: np.ndarray
    shift: np.ndarray
    normal: np.ndarray
    image: np.ndarray
    zone: np.ndarray
    weight: np.ndarray
    slip0: np.ndarray
    x0i: np.ndarray
    x0j: np.ndarray

    @property
    def n(self) -> int:
        return len(self.fi)

    @staticmethod
    def empty() -> ContactElements:
        z = np.zeros
        return ContactElements(z(0, np.int64), z(0), z((0, 2)), z(0, np.int64), z(0), z((0, 2)),
                               z((0, 3, 3)), z((0, 3)), z((0, 3)), z(0, np.int64),
                               z(0, np.int64), z(0), z((0, 3)), z((0, 3)), z((0, 3)))  # fmt: skip


@dataclass
class Contact:
    """The contact and friction between the fibres of an assembly (see the module).

    ``images`` lists, for a periodic cell, the screw motions ``(R, d)`` that carry the
    fibres onto their images across the faces (the identity first), and ``joints`` the
    pairs ``(i, j)`` whose ends join across the faces (the end of ``i`` is the start of
    ``j``'s image by the first non-identity image): near the joints these are one wire, not
    two in contact."""

    assembly: object
    settings: ContactSettings = field(default_factory=ContactSettings)
    images: list = field(default_factory=lambda: [IDENTITY])
    joints: list = field(default_factory=list)
    elements: ContactElements = field(default_factory=ContactElements.empty)
    stiffness: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        fibres = self.assembly.fibres
        self.radius = np.array([f.radius for f in fibres])
        self.young = np.array([f.material.young for f in fibres])
        self.lengths = [f.element_lengths() for f in fibres]
        self._joint = {(int(i), int(j)) for i, j in self.joints}

    # -- positions -------------------------------------------------------------------------

    def _fibre_q(self, q, k):
        return q[self.assembly.fibre_slice(k)]

    def _particles(self, q, fib, t, xi, rot=None, shift=None):
        """The positions of particles (fibres, abscissas, section coordinates), carried
        by their images, and the coefficients of their nodes (k, 3 nodes) with their
        node numbers."""
        out = np.empty((len(fib), 3))
        coefs = np.empty((len(fib), 3, 3))  # node, field
        nodes = np.empty((len(fib), 3), dtype=np.int64)
        for k in np.unique(fib):
            sel = np.flatnonzero(fib == k)
            qf = self._fibre_q(q, k)
            n_el = (len(qf) - 1) // 2
            e, x = _locate(t[sel], n_el)
            n, _ = shape_functions(x)
            local = 2 * e[:, None] + np.arange(3)[None, :]
            c = np.stack([n, n * xi[sel, 0, None], n * xi[sel, 1, None]], axis=2)
            out[sel] = np.einsum("knf,knfj->kj", c, qf[local])
            coefs[sel] = c
            nodes[sel] = self.assembly.first[k] + local
        if rot is not None:
            out = np.einsum("kij,kj->ki", rot, out) + shift
        return out, coefs, nodes

    # -- detection -------------------------------------------------------------------------

    def _power(self, g: int, images=None):
        """The screw motion ``S^g`` of the cell (the identity without images)."""
        images = self.images if images is None else images
        if g == 0 or len(images) < 2:
            return np.eye(3), np.zeros(3)
        rot, d = images[1]
        if g < 0:
            rot, d = rot.T, -rot.T @ d
        out_r, out_d = np.eye(3), np.zeros(3)
        for _ in range(abs(g)):
            out_r, out_d = rot @ out_r, rot @ out_d + d
        return out_r, out_d

    def _pieces(self):
        """The images of the cell where the pieces of wires that may touch a fibre lie."""
        return (-1, 0, 1) if len(self.images) > 1 else (0,)

    def _plane(self, q, j, g, t0, x_int, t_int):
        """The abscissa where the plane normal to ``t_int`` through ``x_int`` cuts the
        piece ``j`` of the image ``g`` (Newton's method from ``t0``), and the residual of
        the plane there (zero when the plane cuts the piece within it)."""
        rot, d = self._power(g)
        x = (x_int - d) @ rot  # the plane in the frame of the fibre itself
        n = t_int @ rot
        qf = self._fibre_q(q, j)
        m = (len(qf) - 1) // 2
        t = np.array(t0, dtype=float)
        for _ in range(25):
            r, dr, _, _ = centreline(qf, t)
            phi = np.einsum("kj,kj->k", r - x, n)
            dphi = np.einsum("kj,kj->k", dr, n)
            step = np.where(np.abs(dphi) > 1e-300, phi / np.where(dphi == 0, 1.0, dphi), 0.0)
            t = np.clip(t - step, 0.0, float(m))
            if np.max(np.abs(step), initial=0.0) < 1e-12 * max(1.0, m):
                break
        r = centreline(qf, t)[0]
        return t, np.abs(np.einsum("kj,kj->k", r - x, n))

    def _section(self, q, j, g, t0, x_int, t_int):
        """The piece of wire, the image and the abscissa where the plane normal to
        ``t_int`` through ``x_int`` cuts the wire of fibre ``j`` in the image ``g``: when it
        meets it beyond an end of the fibre, it cuts the fibre that continues it across a
        face of the cell (a joint), in the next image."""
        fib = np.full(len(t0), j, dtype=np.int64)
        img = np.full(len(t0), g, dtype=np.int64)
        t = np.array(t0, dtype=float)
        todo = np.ones(len(t0), dtype=bool)
        for _ in range(3):
            for key in {(int(a), int(b)) for a, b in zip(fib[todo], img[todo], strict=True)}:
                sel = np.flatnonzero(todo & (fib == key[0]) & (img == key[1]))
                tt, res = self._plane(q, key[0], key[1], t[sel], x_int[sel], t_int[sel])
                t[sel] = tt
                m = self.assembly.fibres[key[0]].n_elements
                ok = res <= 1e-6 * float(self.radius[key[0]])
                done = sel[ok]
                todo[done] = False
                after = sel[~ok & (tt >= m)]
                before = sel[~ok & (tt <= 0.0)]
                if key[0] in self._next and len(after):
                    fib[after], img[after], t[after] = self._next[key[0]], key[1] + 1, 0.0
                else:
                    todo[after] = False
                if key[0] in self._prev and len(before):
                    k = self._prev[key[0]]
                    fib[before], img[before] = k, key[1] - 1
                    t[before] = float(self.assembly.fibres[k].n_elements)
                else:
                    todo[before] = False
            if not todo.any():
                break
        return fib, img, t

    def detect(self, q, previous: ContactElements | None = None, reference=None,
               reference_images=None) -> ContactElements:  # fmt: skip
        """The contact elements of the configuration ``q`` (see the module), with the
        reversible slips carried from ``previous`` (the elements of the end of the step
        before) by the abscissas of their particles, and the positions of their particles
        in the configuration ``reference`` (the start of the step: the origin of their
        slips over it; default ``q``), the images there by ``reference_images`` (those of
        the start of the step; default the current ones).

        The elements stand at fixed abscissas of the first fibre of each pair, two per
        element (Durville's spacing): each anchor close to a piece of another wire (in the
        cell or in an image across its faces) makes an element, the second particle on the
        piece that the plane of the intermediate geometry cuts; a contact is counted once,
        by the first fibre of the pair (or the image ahead, for a wire and its own image)."""
        s = self.settings
        fibres = self.assembly.fibres
        self._next = {int(i): int(j) for i, j in self.joints}
        self._prev = {int(j): int(i) for i, j in self.joints}
        shortest = [float(np.min(lengths)) for lengths in self.lengths]

        def anchors(i, j):
            """The anchors of the pair on fibre i: ``spacing`` times the shorter element of
            the two fibres apart (at least two per element of i)."""
            key = (i, j)
            if key not in cache:
                m = fibres[i].n_elements
                h = s.spacing * min(shortest[i], shortest[j])
                per = max(2, math.ceil(float(np.max(self.lengths[i])) / h))
                t = (np.arange(per * m) + 0.5) / per
                r, dr = centreline(self._fibre_q(q, i), t)[:2]
                w = np.repeat(self.lengths[i] / per, per)
                cache[key] = (t, r, dr / np.linalg.norm(dr, axis=1, keepdims=True), w)
            return cache[key]

        cache: dict = {}
        fine = []
        for k, f in enumerate(fibres):
            t = np.linspace(0.0, f.n_elements, 16 * f.n_elements + 1)
            r, dr = centreline(self._fibre_q(q, k), t)[:2]
            fine.append((t, r, dr / np.linalg.norm(dr, axis=1, keepdims=True)))
        rows = {k: [] for k in ("fi", "ta", "ti", "fj", "gj", "tj", "w")}
        for j, (tj, rj, uj0) in enumerate(fine):
            for g in self._pieces():
                rot, d = self._power(g)
                tree = cKDTree(rj @ rot.T + d)
                uj_all = uj0 @ rot.T
                for i in range(len(fibres)):
                    if i > j or (i == j and g != 1):
                        continue
                    ta, ra, ua, wa = anchors(i, j)
                    prox = s.proximity * (self.radius[i] + self.radius[j])
                    dist, idx = tree.query(ra, distance_upper_bound=prox)
                    close = np.flatnonzero(np.isfinite(dist))
                    if not len(close):
                        continue
                    k = idx[close]
                    pj = (rj[k] @ rot.T) + d
                    uj = uj_all[k] * np.sign(np.einsum("kj,kj->k", ua[close], uj_all[k])
                                             + 1e-300)[:, None]  # fmt: skip
                    x_int = 0.5 * (ra[close] + pj)
                    t_int = ua[close] + uj
                    t_int /= np.linalg.norm(t_int, axis=1, keepdims=True)
                    ti, res = self._plane(q, i, 0, ta[close], x_int, t_int)
                    keep = res <= 1e-6 * float(self.radius[i])
                    fj, gj, tjj = self._section(q, j, g, tj[k], x_int, t_int)
                    rows["fi"].append(np.full(int(keep.sum()), i))
                    rows["ta"].append(ta[close][keep])
                    rows["ti"].append(ti[keep])
                    rows["fj"].append(fj[keep])
                    rows["gj"].append(gj[keep])
                    rows["tj"].append(tjj[keep])
                    rows["w"].append(wa[close][keep])
        if not rows["fi"] or not sum(len(a) for a in rows["fi"]):
            self.elements = ContactElements.empty()
            self._keys = []
            return self.elements
        fi = np.concatenate(rows["fi"]).astype(np.int64)
        ta = np.concatenate(rows["ta"])
        ti = np.concatenate(rows["ti"])
        fj = np.concatenate(rows["fj"]).astype(np.int64)
        gi = np.concatenate(rows["gj"]).astype(np.int64)
        tj = np.concatenate(rows["tj"])
        weight = np.concatenate(rows["w"])
        # one element per anchor and piece (an anchor near a face may reach a piece through
        # the cell and through an image); none on the piece of the anchor itself (the same
        # wire across a joint); each contact by the first fibre of its pair
        own = (fi < fj) | ((fi == fj) & (gi == 1))
        _, first = np.unique(np.stack([fi, np.round(ta * 1e9), fj, gi], axis=1), axis=0,
                             return_index=True)  # fmt: skip
        keep = np.zeros(len(fi), dtype=bool)
        keep[first] = True
        keep &= own
        fi, ti, fj, gi, tj, weight = fi[keep], ti[keep], fj[keep], gi[keep], tj[keep], weight[keep]
        if not len(fi):
            self.elements = ContactElements.empty()
            self._keys = []
            return self.elements
        ti, fj, gi, tj = self._crossings(q, fi, ti, fj, gi, tj)
        powers = {int(g): self._power(int(g)) for g in np.unique(gi)}
        rot = np.stack([powers[int(g)][0] for g in gi])
        shift = np.stack([powers[int(g)][1] for g in gi])
        ci, ti_vec, g1i, g2i = self._frames(q, fi, ti)
        cj, tj_vec, g1j, g2j = self._frames(q, fj, tj)
        cj = np.einsum("kij,kj->ki", rot, cj) + shift
        tj_vec = np.einsum("kij,kj->ki", rot, tj_vec)
        g1j = np.einsum("kij,kj->ki", rot, g1j)
        g2j = np.einsum("kij,kj->ki", rot, g2j)
        dvec = cj - ci
        normal = self._normals(ti_vec, tj_vec, dvec)
        # the particles toward the centre of the other section (Durville: the direction
        # between the centres, not the normal, so that sections side by side across a
        # crossing do not touch)
        xi_i = self._support(g1i, g2i, dvec, self.radius[fi])
        xi_j = self._support(g1j, g2j, -dvec, self.radius[fj])
        keys = sorted({(int(a), int(b), int(c)) for a, b, c in zip(fi, fj, gi, strict=True)})
        index = {key: n for n, key in enumerate(keys)}
        zone = np.array(
            [index[(int(a), int(b), int(c))] for a, b, c in zip(fi, fj, gi, strict=True)]
        )
        out = ContactElements(fi, ti, xi_i, fj, tj, xi_j, rot, shift, normal, gi, zone, weight,
                              np.zeros((len(fi), 3)), np.zeros((len(fi), 3)),
                              np.zeros((len(fi), 3)))  # fmt: skip
        start = q if reference is None else reference
        old = {int(g): self._power(int(g), reference_images) for g in np.unique(gi)}
        rot0 = np.stack([old[int(g)][0] for g in gi])
        shift0 = np.stack([old[int(g)][1] for g in gi])
        out.x0i = self._particles(start, fi, ti, xi_i)[0]
        out.x0j = self._particles(start, fj, tj, xi_j, rot0, shift0)[0]
        if previous is not None and previous.n and self.settings.friction > 0.0:
            out.slip0 = self._carry(previous, out, ti_vec, normal)
        for key in keys:
            if key not in self.stiffness:
                i, j, _ = key
                sel = zone == index[key]
                self.stiffness[key] = self.settings.stiffness * min(self.young[i], self.young[j]) \
                    * float(np.mean(weight[sel]))  # fmt: skip
        self._keys = keys
        self.elements = out
        return out

    def _crossings(self, q, fi, ti, fj, gi, tj):
        """The elements where fibres meet at a point: on each run of elements of a pair, the
        one nearest the other fibre where the distance between the centrelines dips (at an
        end of the run too, near a face of the cell), moved to the exact point of least
        distance between them (:meth:`_closest`): where fibres that cross touch, or fibres
        nearly parallel that roll over one another, which the spacing of the anchors would
        miss; the runs of a line contact (a constant distance) are left as they are. Gives
        the abscissas, the second fibres and their images."""
        ti, tj = np.array(ti, dtype=float), np.array(tj, dtype=float)
        fj, gi = np.array(fj), np.array(gi)
        powers = {int(g): self._power(int(g)) for g in np.unique(gi)}
        rot = np.stack([powers[int(g)][0] for g in gi])
        shift = np.stack([powers[int(g)][1] for g in gi])
        ci = self._frames(q, fi, ti)[0]
        cj = np.einsum("kij,kj->ki", rot, self._frames(q, fj, tj)[0]) + shift
        dist = np.linalg.norm(cj - ci, axis=1)
        keys = np.stack([fi, fj, gi], axis=1)
        for key in np.unique(keys, axis=0):
            run = np.flatnonzero(np.all(keys == key[None, :], axis=1))
            run = run[np.argsort(ti[run])]
            i, j, g = (int(v) for v in key)
            d = dist[run]
            dip = 1e-4 * float(self.radius[i] + self.radius[j])
            if len(run) == 1:
                candidates = [0]
            else:
                candidates = [
                    k
                    for k in range(len(run))
                    if (d[k] <= d[k - 1] - dip if k > 0 else d[k] <= d[k + 1] - dip)
                    and (d[k] <= d[k + 1] + dip if k < len(run) - 1 else True)
                ]
            for k in candidates:
                e = run[k]
                found = self._closest(q, i, float(ti[e]), j, g, float(tj[e]))
                if found is not None and found[4] <= d[k]:
                    ti[e], fj[e], gi[e], tj[e] = found[:4]
        return ti, fj, gi, tj

    def _closest(self, q, i, a, j, g, b):
        """The point of least distance between the centreline of fibre ``i`` and that of
        fibre ``j`` in the image ``g``, from the abscissas ``(a, b)``: Newton's method on the
        two, with the curvatures of the centrelines (which alone fix the point along fibres
        nearly parallel), a step of Gauss-Newton where the Hessian is not positive; on fibre
        ``j``, past an end, onto the fibre that continues it across a face. Gives ``(a, j,
        g, b, distance)``, or None when the point lies beyond the ends of fibre ``i`` or the
        iterations fail."""
        qi = self._fibre_q(q, i)
        mi = self.assembly.fibres[i].n_elements
        for _ in range(4):
            qj = self._fibre_q(q, j)
            mj = self.assembly.fibres[j].n_elements
            rot, d = self._power(g)
            best = None
            size = math.inf
            for _ in range(40):
                ri, dri, ddri = _curve(qi, a)
                rj, drj, ddrj = _curve(qj, b)
                gap = (rot @ rj + d) - ri
                dist = float(np.linalg.norm(gap))
                if best is None or dist < best[0]:
                    best = (dist, a, b)
                dx, ddx = rot @ drj, rot @ ddrj
                grad = np.array([-gap @ dri, gap @ dx])
                gn = np.array([[dri @ dri, -dri @ dx], [-dri @ dx, dx @ dx]])
                hess = gn + np.diag([-gap @ ddri, gap @ ddx])
                use = hess if np.all(np.linalg.eigvalsh(hess) > 1e-12 * np.trace(gn)) else gn
                if abs(np.linalg.det(use)) < 1e-14 * float(gn[0, 0] * gn[1, 1]):
                    return None
                step = -np.linalg.solve(use, grad)
                size = abs(float(step[0])) + abs(float(step[1]))
                if size < 1e-12 * (1.0 + mi + mj):
                    break
                a = float(np.clip(a + step[0], -1.0, mi + 1.0))
                b = float(np.clip(b + step[1], -1.0, mj + 1.0))
            else:
                # the tangents jump between elements: at a node the steps go back and forth
                if size > 1e-2:
                    return None
                _, a, b = best
            if not 0.0 < a < mi:
                return None
            if 0.0 <= b <= mj:
                ri = _curve(qi, a)[0]
                rj = _curve(qj, b)[0]
                return a, j, g, b, float(np.linalg.norm(rot @ rj + d - ri))
            if b > mj and j in self._next:
                j, g, b = self._next[j], g + 1, 0.0
            elif b < 0.0 and j in self._prev:
                j, g = self._prev[j], g - 1
                b = float(self.assembly.fibres[j].n_elements)
            else:
                return None
        return None

    def _frames(self, q, fib, t):
        c = np.empty((len(fib), 3))
        tv = np.empty((len(fib), 3))
        g1 = np.empty((len(fib), 3))
        g2 = np.empty((len(fib), 3))
        for k in np.unique(fib):
            sel = np.flatnonzero(fib == k)
            r, dr, a, b = centreline(self._fibre_q(q, k), t[sel])
            c[sel], g1[sel], g2[sel] = r, a, b
            tv[sel] = dr / np.linalg.norm(dr, axis=1, keepdims=True)
        return c, tv, g1, g2

    def _normals(self, ti, tj, d):
        th1, th2 = (math.radians(a) for a in self.settings.angles)
        tj = tj * np.sign(np.einsum("kj,kj->k", ti, tj) + 1e-300)[:, None]
        mean = 0.5 * (ti + tj)
        b = np.cross(mean, d)
        n3 = np.cross(b, mean)
        n3 /= np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-300)
        n2 = np.cross(ti, tj)
        norm2 = np.linalg.norm(n2, axis=1, keepdims=True)
        n2 = np.where(norm2 > 1e-12, n2 / np.maximum(norm2, 1e-300), n3)
        n2 *= np.sign(np.einsum("kj,kj->k", n2, d) + 1e-300)[:, None]
        theta = np.arccos(np.clip(np.einsum("kj,kj->k", ti, tj), -1.0, 1.0))
        a = np.clip((theta - th1) / max(th2 - th1, 1e-12), 0.0, 1.0)[:, None]
        n = (1.0 - a) * n3 + a * n2
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        d_n = np.linalg.norm(d, axis=1, keepdims=True)
        n = np.where(np.linalg.norm(n, axis=1, keepdims=True) > 0.5, n, d / np.maximum(d_n, 1e-300))
        return n

    @staticmethod
    def _support(g1, g2, direction, radius):
        """The section coordinates of the particle of the contour farthest along
        ``direction`` (the support point of the deformed section)."""
        a = np.einsum("kj,kj->k", g1, direction)
        b = np.einsum("kj,kj->k", g2, direction)
        n = np.hypot(a, b)
        n = np.where(n > 1e-300, n, 1.0)
        return radius[:, None] * np.stack([a / n, b / n], axis=1)

    def _carry(self, previous: ContactElements, new: ContactElements, tangents, normals):
        """The reversible slips of the previous elements, in their frames (tangent of the
        first fibre, its normal), interpolated in the abscissa of the first fibre of each
        pair of fibres."""
        out = np.zeros((new.n, 3))
        old_keys = np.stack([previous.fi, previous.fj, previous.image], axis=1)
        new_keys = np.stack([new.fi, new.fj, new.image], axis=1)
        for key in {tuple(k) for k in new_keys.tolist()}:
            o = np.flatnonzero(np.all(old_keys == np.array(key)[None, :], axis=1))
            n = np.flatnonzero(np.all(new_keys == np.array(key)[None, :], axis=1))
            if not len(o):
                continue
            order = np.argsort(previous.ti[o])
            o = o[order]
            e1o, e2o = self._tangent_frame(previous.slip_frame_t[o], previous.normal[o])
            c1 = np.einsum("kj,kj->k", previous.slip0[o], e1o)
            c2 = np.einsum("kj,kj->k", previous.slip0[o], e2o)
            a = np.interp(new.ti[n], previous.ti[o], c1, left=0.0, right=0.0)
            b = np.interp(new.ti[n], previous.ti[o], c2, left=0.0, right=0.0)
            e1, e2 = self._tangent_frame(tangents[n], normals[n])
            out[n] = a[:, None] * e1 + b[:, None] * e2
        return out

    @staticmethod
    def _tangent_frame(t, n):
        e1 = t - np.einsum("kj,kj->k", t, n)[:, None] * n
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-300)
        return e1, np.cross(n, e1)

    # -- forces ----------------------------------------------------------------------------

    def _penalty(self, gap, k, p_reg):
        """The normal force (>= 0) and its stiffness ``-dR/dg`` of the regularized penalty."""
        pen = -gap
        force = np.where(pen <= 0.0, 0.0, np.where(pen < p_reg, 0.5 * k * pen * pen / p_reg,
                                                    k * (pen - 0.5 * p_reg)))  # fmt: skip
        stiff = np.where(pen <= 0.0, 0.0, np.where(pen < p_reg, k * pen / p_reg, k))
        return force, stiff

    def state(self, q):
        """The gaps, the normal forces and their stiffnesses, the tangential slips and
        forces, and the tangents of friction of the elements at ``q``."""
        el = self.elements
        s = self.settings
        xi_, ci, ni = self._particles(q, el.fi, el.ti, el.xi_i)
        xj_, cj, nj = self._particles(q, el.fj, el.tj, el.xi_j, el.rot, el.shift)
        gap = np.einsum("kj,kj->k", xj_ - xi_, el.normal)
        rmin = np.minimum(self.radius[el.fi], self.radius[el.fj])
        p_max = (s.penetration if s.penetration is not None else 0.0) * rmin
        p_reg = s.regularization * rmin
        k = np.array([self.stiffness[self._keys[z]] for z in el.zone]) if el.n else np.zeros(0)
        fn, kn = self._penalty(gap, k, p_reg)
        out = {"gap": gap, "fn": fn, "kn": kn, "xi": xi_, "xj": xj_, "ci": ci, "cj": cj,
               "ni": ni, "nj": nj, "p_max": p_max}  # fmt: skip
        if s.friction > 0.0:
            nn = el.normal
            rel = (xj_ - el.x0j) - (xi_ - el.x0i)
            rel -= np.einsum("kj,kj->k", rel, nn)[:, None] * nn
            slip = el.slip0 + rel
            slip -= np.einsum("kj,kj->k", slip, nn)[:, None] * nn
            u_rev = s.reversible * rmin
            norm = np.linalg.norm(slip, axis=1)
            stick = norm <= u_rev
            scale = np.where(stick, s.friction * fn / u_rev,
                             s.friction * fn / np.maximum(norm, 1e-300))  # fmt: skip
            # the direction of the friction per unit of normal force: dR_T / dR_N
            unit = np.where(stick[:, None], slip / u_rev[:, None],
                            slip / np.maximum(norm, 1e-300)[:, None])  # fmt: skip
            out.update(slip=slip, ft=scale[:, None] * slip, kt=scale, stick=stick, u_rev=u_rev,
                       dft=s.friction * unit)  # fmt: skip
        return out

    def forces(self, q, tangent: bool = True):
        """The forces of the contact (the gradient of its potential: the opposite of the
        forces on the fibres) and their tangent, over all the degrees of freedom; only the
        elements that press (and rub) carry any."""
        n_dofs = self.assembly.n_dofs
        el = self.elements
        f = np.zeros(n_dofs)
        empty = sparse.csr_matrix((n_dofs, n_dofs)) if tangent else None
        if not el.n:
            return f, empty
        st = self.state(q)
        on = np.flatnonzero(st["fn"] > 0.0)
        if not len(on):
            return f, empty
        nn = el.normal[on]
        rot = el.rot[on]
        # the force on the second particle (from the first), as applied: fn N + friction
        applied = st["fn"][on, None] * nn
        if "ft" in st:
            applied = applied - st["ft"][on]
        # on fibre i: -applied; the gradient (resisting forces) has the opposite signs
        self._scatter(f, st["ni"][on], st["ci"][on], applied)
        back = np.einsum("kji,kj->ki", rot, applied)  # to the frame of fibre j
        self._scatter(f, st["nj"][on], st["cj"][on], -back)
        if not tangent:
            return f, None
        # the stiffness in the relative displacement of the particles: kn N N + kt (I - N N)
        nnT = nn[:, :, None] * nn[:, None, :]
        kmat = st["kn"][on, None, None] * nnT
        if "kt" in st:
            kmat = kmat + st["kt"][on, None, None] * (np.eye(3)[None] - nnT)
            # the friction follows the normal force: -μ kn (unit ⊗ N)
            kmat = kmat - st["kn"][on, None, None] * (st["dft"][on, :, None] * nn[:, None, :])
        # the relative displacement: x_j - x_i = R (Σ c_j q_j) - Σ c_i q_i
        k = len(on)
        dofs_i = self._dofs(st["ni"][on])  # (k, 27)
        dofs_j = self._dofs(st["nj"][on])
        bi = -self._block(st["ci"][on], np.broadcast_to(np.eye(3), (k, 3, 3)))  # (k, 3, 27)
        bj = self._block(st["cj"][on], rot)
        b = np.concatenate([bi, bj], axis=2)  # (k, 3, 54)
        dofs = np.concatenate([dofs_i, dofs_j], axis=1)  # (k, 54)
        kloc = np.swapaxes(b, 1, 2) @ (kmat @ b)
        rows = np.broadcast_to(dofs[:, :, None], (k, 54, 54)).ravel()
        cols = np.broadcast_to(dofs[:, None, :], (k, 54, 54)).ravel()
        mat = sparse.coo_matrix((kloc.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
        return f, mat

    @staticmethod
    def _dofs(nodes):
        return (9 * nodes[:, :, None] + np.arange(9)[None, None, :]).reshape(len(nodes), 27)

    @staticmethod
    def _block(coefs, rot):
        """The map (k, 3, 27) from the 27 nodal degrees of freedom of the element of a
        particle to its position (turned by ``rot``)."""
        k = len(coefs)
        out = np.zeros((k, 3, 3, 3, 3))  # (k, a, node, field, comp)
        for a in range(3):
            for c in range(3):
                out[:, a, :, :, c] = coefs * rot[:, a, c, None, None]
        return out.reshape(k, 3, 27)

    def _scatter(self, f, nodes, coefs, vec):
        """Adds the force ``vec`` of each particle to the degrees of freedom of its nodes."""
        contrib = coefs[:, :, :, None] * vec[:, None, None, :]  # (k, node, field, comp)
        dofs = self._dofs(nodes)
        np.add.at(f, dofs.ravel(), contrib.reshape(-1))

    def move_images(self, images) -> None:
        """Carries the images of the cell (and those of the elements, by their powers) to
        new screw motions, the elements otherwise held (for the tangent of a cell)."""
        self.images = list(images)
        el = self.elements
        if el.n:
            powers = {int(g): self._power(int(g)) for g in np.unique(el.image)}
            el.rot = np.stack([powers[int(g)][0] for g in el.image])
            el.shift = np.stack([powers[int(g)][1] for g in el.image])

    def image_gradient(self, q):
        """The particles that images carry and press (their powers ``g``, their positions
        before the image, in the frame of their fibre) and the gradient of the potential of
        the contact with respect to their positions (the opposite of the forces on them):
        the work of the contact across the faces of a cell when its strains move the
        images."""
        el = self.elements
        none = (np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.zeros((0, 3)))
        if not el.n:
            return none
        st = self.state(q)
        on = np.flatnonzero((st["fn"] > 0.0) & (el.image != 0))
        if not len(on):
            return none
        applied = st["fn"][on, None] * el.normal[on]
        if "ft" in st:
            applied = applied - st["ft"][on]
        x = self._particles(q, el.fj[on], el.tj[on], el.xi_j[on])[0]
        return el.image[on], x, -applied

    # -- after a solution --------------------------------------------------------------------

    def adapt(self, q) -> float:
        """Adapts the stiffness of each zone to its largest penetration (see the module) and
        gives the largest penetration relative to its target."""
        el = self.elements
        if not el.n or self.settings.penetration is None:
            return 0.0
        st = self.state(q)
        worst = 0.0
        for z, key in enumerate(self._keys):
            sel = el.zone == z
            if not sel.any():
                continue
            pen = float(np.max(-st["gap"][sel]))
            target = float(np.max(st["p_max"][sel]))
            if pen > 0.0:
                factor = min(max(pen / target, 0.2), 5.0)
                self.stiffness[key] *= factor
                worst = max(worst, pen / target)
        return worst

    def store(self, q) -> ContactElements:
        """The elements at the end of a step, with their reversible slips (for the next)."""
        el = self.elements
        if el.n and self.settings.friction > 0.0:
            st = self.state(q)
            slip = st["slip"]
            norm = np.linalg.norm(slip, axis=1)
            u_rev = st["u_rev"]
            el.slip0 = np.where((norm > u_rev)[:, None], slip * (u_rev / np.maximum(norm, 1e-300))
                                [:, None], slip)  # fmt: skip
            el.slip_frame_t = self._frames(q, el.fi, el.ti)[1]
        return el

    def summary(self, q) -> dict:
        """The number of elements, the forces they carry and the largest penetration."""
        el = self.elements
        if not el.n:
            return {"elements": 0, "normal_force": 0.0, "penetration": 0.0}
        st = self.state(q)
        out = {"elements": int(el.n), "active": int(np.sum(st["fn"] > 0.0)),
               "normal_force": float(np.sum(st["fn"])),
               "penetration": float(max(0.0, np.max(-st["gap"])))}  # fmt: skip
        if "stick" in st:
            out["sliding"] = int(np.sum(~st["stick"] & (st["fn"] > 0.0)))
        return out
