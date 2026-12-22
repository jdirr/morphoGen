"""The geometrically exact Kirchhoff-Love shell of a cut sheet, for the rotations of tens of
degrees of multi-cut actuators, beyond the Foppl-von Karman plate (:mod:`.plate`).

The reference sheet is flat, ``X = (x, y, 0)``; its points move to ``phi = X + u`` with
``u`` the three components of the displacement, all on quadratic Lagrange elements. The
membrane strain is the Green-Lagrange strain of the surface, ``E = (grad phi^T grad phi -
I) / 2``, and the bending strain is measured with the unit normal of the deformed surface,
``K_ab = phi_,ab . n``, ``n = phi_,1 x phi_,2 / |phi_,1 x phi_,2|``; the energy is that of
the plate with ``E`` and ``K`` in place of its strain and curvature (St Venant-Kirchhoff,
or the compressible neo-Hookean membrane), as in the KiriSMILES engine (Hanakata 2026,
arXiv:2612.00034, Sec. IV C).

The bending energy takes second derivatives of ``phi``, whose slopes jump across the
edges of the elements: the C0 interior penalty method (Engel et al. 2002, Brenner &
Sung 2005) adds on each interior edge ``e`` the energy

    integral_e  <M_nn> theta + alpha D / (2 h_e) theta^2  ds,

where ``theta = [d_n phi] . <n>`` is the kink between the two triangles (the jump of the
tangent vector along the normal ``n`` of the edge, from the side that ``n`` leaves to the
side it enters, projected on the mean normal of the surface), ``<M_nn>`` the mean bending
moment across the edge, ``h_e`` the mean diameter of the two triangles and ``alpha`` the
penalty (10). Its first term makes the method consistent, its second stable. The lips of
the cuts are boundaries of the mesh: no penalty acts across them, and the sheet folds
freely there. The clamped ends hold their rotation by Nitsche's terms of the same form,
``- M_nn theta + alpha D / (2 h_e) theta^2`` with ``theta = (d_n phi - n_ref) . n`` along
the outward normal ``n_ref`` of the end.

The energy, its gradient (the internal forces) and its Hessian (the tangent stiffness)
are exact: the derivatives of the normal are written out, so that Newton's method
converges quadratically. The linear analyses about the flat state (the in-plane problem,
the buckling, Koiter's coefficient) are those of the plate (:class:`~.plate.Plate`),
with the bending of the interior penalty. Past the threshold, the path is broken out of
the flat state by a small transverse load in the shape of the first mode, as in the
engine of the paper.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.sparse import csr_matrix

from morphogen import stopping
from morphogen.kirigami.plate import (
    PET,
    Material,
    Path,
    Plate,
    _group,
    _minimize,
    _seed,
    _vector,
)

log = logging.getLogger(__name__)

#: The penalty ``alpha`` of the kinks across the edges
PENALTY = 10.0

# Gauss-Legendre on [0, 1]: three points (exact to degree five) and their weights (sum 1)
_GT = np.array([0.5 - 0.5 * math.sqrt(0.6), 0.5, 0.5 + 0.5 * math.sqrt(0.6)])
_GW = np.array([5.0, 8.0, 5.0]) / 18.0
# the Voigt factors of the curvature (K11, K22, 2 K12) and of the strain
_F = np.array([1.0, 1.0, 2.0])
# the vertices of the local edges of a triangle (edge k is opposite vertex k)
_LOCAL = np.array([[1, 2], [2, 0], [0, 1]])
# the points of the local variables processed at once (bounds the memory of the Hessians)
_CHUNK = 4096


def _skew(v: np.ndarray) -> np.ndarray:
    """The matrices ``[v]x`` of the cross products ``v x .`` (``(..., 3, 3)``)."""
    z = np.zeros(v.shape[:-1])
    x, y, w = v[..., 0], v[..., 1], v[..., 2]
    return np.stack(
        [np.stack([z, -w, y], -1), np.stack([w, z, -x], -1), np.stack([-y, x, z], -1)], -2
    )


class _Frame:
    """The unit normal ``n = a1 x a2 / |a1 x a2|`` of a surface at points where its tangent
    vectors are ``a = (a1, a2)`` (``(N, 6)``), and the derivatives of ``v . n`` with
    respect to ``a`` for vectors ``v`` held fixed."""

    def __init__(self, a: np.ndarray):
        a1, a2 = a[:, :3], a[:, 3:]
        m = np.cross(a1, a2)
        self.j = np.linalg.norm(m, axis=1)
        self.n = m / self.j[:, None]
        # d m / d a: m = a1 x a2, dm = -[a2]x da1 + [a1]x da2
        self.ja = np.concatenate([-_skew(a2), _skew(a1)], axis=2)  # (N, 3, 6)
        p = np.eye(3) - self.n[:, :, None] * self.n[:, None, :]
        self.dn = np.matmul(p, self.ja) / self.j[:, None, None]  # d n / d a (N, 3, 6)

    def grad(self, v: np.ndarray) -> np.ndarray:
        """``d (v . n) / d a`` (``(N, 6)``)."""
        return np.matmul(v[:, None, :], self.dn)[:, 0]

    def hess(self, v: np.ndarray) -> np.ndarray:
        """``d2 (v . n) / d a2`` (``(N, 6, 6)``): through ``n(m)`` and ``m(a)``, bilinear."""
        n, j = self.n, self.j
        vn = np.einsum("ni,ni->n", v, n)
        nn = n[:, :, None] * n[:, None, :]
        hm = (
            -(v[:, :, None] * n[:, None, :] + n[:, :, None] * v[:, None, :])
            - vn[:, None, None] * np.eye(3)
            + 3.0 * vn[:, None, None] * nn
        ) / (j * j)[:, None, None]
        out = np.matmul(np.swapaxes(self.ja, 1, 2), np.matmul(hm, self.ja))
        g = (v - vn[:, None] * n) / j[:, None]  # d (v . n) / d m
        sk = _skew(g)
        out[:, :3, 3:] -= sk  # d2 m / da1 da2 contracted with g: -[g]x
        out[:, 3:, :3] += sk
        return out


def _outer(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, :, None] * v[:, None, :]


def _p2_values(lam: np.ndarray) -> np.ndarray:
    """The six quadratic Lagrange functions at barycentric coordinates ``(..., 3)``."""
    out = [lam[..., i] * (2.0 * lam[..., i] - 1.0) for i in range(3)]
    out += [4.0 * lam[..., a] * lam[..., b] for a, b in _LOCAL]
    return np.stack(out, axis=-1)


def _p2_gradients(grad_l: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Their gradients (``(E, nq, 6, 2)``) at barycentric coordinates ``lam`` (``(E, nq,
    3)``) of triangles whose barycentric gradients are ``grad_l`` (``(E, 3, 2)``)."""
    out = [(4.0 * lam[..., i, None] - 1.0) * grad_l[:, None, i] for i in range(3)]
    out += [
        4.0 * (lam[..., a, None] * grad_l[:, None, b] + lam[..., b, None] * grad_l[:, None, a])
        for a, b in _LOCAL
    ]
    return np.stack(out, axis=2)


def _slots(grad: np.ndarray, hess: np.ndarray) -> np.ndarray:
    """The map from the six nodes of a triangle to the local variables at a point
    (``(..., S, 6)``): the derivatives ``d1, d2`` of the displacement, then the
    combinations of its second derivatives given by ``hess`` (``grad`` ``(..., 6, 2)``,
    ``hess`` ``(..., 6, S - 2)``)."""
    return np.concatenate([np.swapaxes(grad, -1, -2), np.swapaxes(hess, -1, -2)], axis=-2)


#: The tangent vectors of the flat sheet, ``e1`` and ``e2``, as six components
_E12 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


class _Points:
    """Points of integration of one kind (in the triangles, on the interior edges, on the
    clamped ends): the map of their nodes to their local variables (``b``: ``(P, S,
    I)``), their weights, their nodes (``(P, I)``), the number ``per`` of the points of
    each element (consecutive) and, on the edges, their normals and penalties."""

    def __init__(self, b, weights, nodes, per, normal=None, kappa=None):
        self.b = b
        self.weights = weights
        self.nodes = nodes  # the nodes of the element of each point (P, I)
        self.per = per  # the points of each element, consecutive
        self.normal = normal
        self.kappa = kappa

    def __len__(self) -> int:
        return len(self.weights)

    @property
    def elements(self) -> int:
        return len(self.weights) // self.per

    def element_nodes(self) -> np.ndarray:
        return self.nodes[:: self.per]


class Shell(Plate):
    """The geometrically exact Kirchhoff-Love shell of a cut sheet (a
    :class:`~morphogen.kirigami.mesh.SheetMesh`) of a :class:`~.plate.Material` under a
    loading ``mode`` (``clamped``, ``roller``, ``biaxial``); ``compress``: the ends pushed
    together; ``penalty``: ``alpha`` of the interior penalty.

    The dofs: the three components of the displacement on the nodes of the quadratic
    elements (the vertices, then the middles of the edges), ``u1``, ``u2`` then ``u3``.
    The linear analyses (:meth:`in_plane`, :meth:`buckling`, :meth:`koiter`,
    :meth:`summary`) are those of :class:`~.plate.Plate` with the bending of the interior
    penalty; the energy, the internal forces and the path are geometrically exact."""

    def __init__(self, mesh, material: Material = PET, mode: str = "clamped", *,
                 compress: bool = False, penalty: float = PENALTY):  # fmt: skip
        super().__init__(mesh, material, mode, compress=compress)
        if not penalty > 0.0:
            raise ValueError("the penalty must be positive")
        self.penalty = float(penalty)
        sp = self.space
        self._wgrad = sp.gu  # the deflection on the quadratic elements
        # the deflection is held along the whole ends (and the sides in the biaxial mode):
        # at the middles of their edges as well as at their vertices
        kinds = (1, 2) if mode == "roller" else (1, 2, 3, 4) if mode == "biaxial" else ()
        extra = [2 * sp.size + sp.n + _group(sp, mesh, k)[1] for k in kinds]
        if extra:
            fixed = np.concatenate([self._fixed, *extra])
            values = np.concatenate([self._pattern, np.zeros(sum(len(e) for e in extra))])
            fixed, first = np.unique(fixed, return_index=True)
            self._fixed, self._pattern = fixed, values[first]
        self._free = np.setdiff1d(np.arange(sp.n_dofs), self._fixed)
        self._bending = self.material.plane(material.young * material.thickness**3 / 12.0)
        self._points = self._integration_points(mesh, mode)
        self._layout = self._sparse_layout()
        # the bending of the flat sheet: the plate's, on the quadratic deflection
        k = self._assemble(np.zeros(sp.n_dofs), True, membrane=False)[2]
        nw = 2 * sp.size
        self.kb = k[nw:, nw:].tocsr()
        self._kb_blocks = None

    # -- the points of integration
    def _integration_points(self, mesh, mode: str) -> dict:
        sp = self.space
        nq = sp.gu.shape[1]
        p2 = np.concatenate([sp.tris, sp.n + sp.tri_edges], axis=1)  # (m, 6)
        bulk = _Points(
            _slots(sp.gu, np.broadcast_to(sp.hu[:, None], (sp.m, nq, 6, 3))).reshape(
                sp.m * nq, 5, 6
            ),
            sp.weights.ravel(),
            np.repeat(p2, nq, axis=0),
            nq,
        )
        out = {"bulk": bulk}
        # the triangles of each edge
        owner = np.repeat(np.arange(sp.m), 3)
        local = np.tile(np.arange(3), sp.m)
        edge = sp.tri_edges.ravel()
        count = np.bincount(edge, minlength=sp.ne)
        p = sp.nodes[sp.tris]
        sides = np.linalg.norm(p[:, _LOCAL[:, 1]] - p[:, _LOCAL[:, 0]], axis=2)
        diameter = sides.max(axis=1)
        d = self.material.bending

        def along(tri, k, ends, nu):
            """The map to the local variables ``(d1, d2, h)`` at the points of the edges
            ``ends`` (``(E, 2)``, global vertices) of triangles ``tri`` (their local edges
            ``k``): the derivatives of the displacement and the vector ``h = sum_k e_k
            H_k`` whose product with the normal of the surface is the bending moment
            ``M_nn`` across the edge of normal ``nu`` (``(E, 2)``)."""
            la = _LOCAL[k, 0]
            lb = _LOCAL[k, 1]
            swap = sp.tris[tri, la] != ends[:, 0]
            la, lb = np.where(swap, lb, la), np.where(swap, la, lb)
            lam = np.zeros((len(tri), len(_GT), 3))
            rows, cols = np.arange(len(tri))[:, None], np.arange(len(_GT))[None, :]
            lam[rows, cols, la[:, None]] = 1.0 - _GT[None, :]
            lam[rows, cols, lb[:, None]] = _GT[None, :]
            grad = _p2_gradients(sp.grad_l[tri], lam)  # (E, nqe, 6, 2)
            cnu = np.stack([nu[:, 0] ** 2, nu[:, 1] ** 2, 2.0 * nu[:, 0] * nu[:, 1]], axis=1)
            e = _F * (cnu @ self._bending)  # M_nn = sum_k e_k H_k . n
            row = np.einsum("ek,eik->ei", e, sp.hu[tri])  # (E, 6)
            hess = np.broadcast_to(row[:, None, :, None], (len(tri), len(_GT), 6, 1))
            return _slots(grad, hess)  # (E, nqe, 3, 6)

        # the interior edges: two triangles, the normal from the first into the second
        inner = np.flatnonzero(count == 2)
        if len(inner):
            order = np.argsort(edge, kind="stable")
            first = np.searchsorted(edge[order], inner)
            ta, tb = owner[order][first], owner[order][first + 1]
            ka, kb = local[order][first], local[order][first + 1]
            ends = sp.edges[inner]
            xa, xb = sp.nodes[ends[:, 0]], sp.nodes[ends[:, 1]]
            length = np.linalg.norm(xb - xa, axis=1)
            nu = sp.normals[inner]
            # the triangle that the normal enters is the side +
            centre_a = sp.nodes[sp.tris[ta]].mean(axis=1)
            enters_a = np.einsum("ei,ei->e", centre_a - xa, nu) > 0.0
            tp, tm = np.where(enters_a, ta, tb), np.where(enters_a, tb, ta)
            kp, km = np.where(enters_a, ka, kb), np.where(enters_a, kb, ka)
            bp, bm = along(tp, kp, ends, nu), along(tm, km, ends, nu)
            ne, nqe = len(inner), len(_GT)
            b = np.zeros((ne, nqe, 6, 12))
            b[:, :, :3, :6], b[:, :, 3:, 6:] = bp, bm
            h_e = 0.5 * (diameter[tp] + diameter[tm])
            out["edges"] = _Points(
                b.reshape(ne * nqe, 6, 12),
                (length[:, None] * _GW[None, :]).ravel(),
                np.repeat(np.concatenate([p2[tp], p2[tm]], axis=1), nqe, axis=0),
                nqe,
                np.repeat(nu, nqe, axis=0),
                np.repeat(self.penalty * d / h_e, nqe),
            )
        # the clamped ends: the rotation held by Nitsche's terms
        if mode == "clamped":
            ends_list, tri_list, k_list, normal_list = [], [], [], []
            single = {int(e): (int(t), int(k)) for e, t, k in zip(edge, owner, local, strict=True)
                      if count[e] == 1}  # fmt: skip
            for kind, outward in ((1, (-1.0, 0.0)), (2, (1.0, 0.0))):
                _, ids = _group(sp, mesh, kind)
                for e in ids:
                    t, k = single[int(e)]
                    ends_list.append(sp.edges[e])
                    tri_list.append(t)
                    k_list.append(k)
                    normal_list.append(outward)
            if tri_list:
                tri, k = np.array(tri_list), np.array(k_list)
                ends = np.array(ends_list)
                length = np.linalg.norm(sp.nodes[ends[:, 1]] - sp.nodes[ends[:, 0]], axis=1)
                nqe = len(_GT)
                normal = np.array(normal_list)
                out["clamps"] = _Points(
                    along(tri, k, ends, normal).reshape(len(tri) * nqe, 3, 6),
                    (length[:, None] * _GW[None, :]).ravel(),
                    np.repeat(p2[tri], nqe, axis=0),
                    nqe,
                    np.repeat(normal, nqe, axis=0),
                    np.repeat(self.penalty * d / diameter[tri], nqe),
                )
        return out

    # -- the energy densities and their derivatives at points
    def _law(self, d: np.ndarray, hessian: bool):
        """The membrane energy density, the stress ``S`` (Voigt) and its tangent at
        derivatives ``d`` (``(N, 6)``) of the displacement (the Green-Lagrange strain
        from them, free of the cancellations of ``a . a - 1``): None where the surface
        degenerates."""
        d1, d2 = d[:, :3], d[:, 3:]
        ev = np.stack(
            [
                d1[:, 0] + 0.5 * np.einsum("ni,ni->n", d1, d1),
                d2[:, 1] + 0.5 * np.einsum("ni,ni->n", d2, d2),
                d1[:, 1] + d2[:, 0] + np.einsum("ni,ni->n", d1, d2),
            ],
            axis=1,
        )  # E11, E22, 2 E12
        mat = self.material
        if mat.law == "svk":
            s = ev @ self.cm
            psi = 0.5 * np.einsum("nk,nk->n", ev, s)
            tangent = np.broadcast_to(self.cm, (len(d), 3, 3)) if hessian else None
            return psi, s, tangent
        c11, c22, c12 = 1.0 + 2.0 * ev[:, 0], 1.0 + 2.0 * ev[:, 1], ev[:, 2]
        det_m1 = 2.0 * (ev[:, 0] + ev[:, 1]) + 4.0 * ev[:, 0] * ev[:, 1] - c12 * c12
        if np.any(det_m1 <= -1.0):
            return None
        det = 1.0 + det_m1
        h, e, nu = mat.thickness, mat.young, mat.poisson
        mu, lam = h * e / (2.0 * (1.0 + nu)), h * e * nu / (1.0 - nu**2)
        lnj = 0.5 * np.log1p(det_m1)
        ci = np.stack([c22 / det, c11 / det, -c12 / det], axis=1)  # C^-1 (11, 22, 12)
        psi = mu * (ev[:, 0] + ev[:, 1] - lnj) + 0.5 * lam * lnj**2
        s = mu * (np.array([1.0, 1.0, 0.0]) - ci) + lam * lnj[:, None] * ci
        if not hessian:
            return psi, s, None
        cmat = np.empty((len(d), 2, 2))
        cmat[:, 0, 0], cmat[:, 1, 1] = ci[:, 0], ci[:, 1]
        cmat[:, 0, 1] = cmat[:, 1, 0] = ci[:, 2]
        pairs = ((0, 0), (1, 1), (0, 1))
        tangent = np.empty((len(d), 3, 3))
        g = mu - lam * lnj
        for r, (i, j) in enumerate(pairs):
            for c, (k, l) in enumerate(pairs):
                tangent[:, r, c] = lam * cmat[:, i, j] * cmat[:, k, l] + g * (
                    cmat[:, i, k] * cmat[:, j, l] + cmat[:, i, l] * cmat[:, j, k]
                )
        return psi, s, tangent

    def _bulk(self, loc: np.ndarray, hessian: bool, membrane: bool = True):
        """The energy density in the triangles, its gradient and Hessian with respect to
        the local variables ``(d1, d2, H11, H22, H12)``: the derivatives of the displacement
        and its second derivatives (``loc``: ``(N, 5, 3)``)."""
        n_pts = len(loc)
        d = loc[:, :2].reshape(n_pts, 6)
        a = d + _E12  # the tangent vectors
        hh = loc[:, 2:]
        g = np.zeros((n_pts, 15))
        hs = np.zeros((n_pts, 15, 15)) if hessian else None
        psi = np.zeros(n_pts)
        if membrane:
            law = self._law(d, hessian)
            if law is None:
                return None
            psi_m, s, tangent = law
            a1, a2 = a[:, :3], a[:, 3:]
            gm = np.zeros((n_pts, 3, 6))
            gm[:, 0, :3], gm[:, 1, 3:] = a1, a2
            gm[:, 2, :3], gm[:, 2, 3:] = a2, a1
            psi += psi_m
            g[:, :6] += np.matmul(s[:, None, :], gm)[:, 0]
            if hessian:
                hs[:, :6, :6] += np.matmul(np.swapaxes(gm, 1, 2), np.matmul(tangent, gm))
                eye = np.eye(3)
                hs[:, :3, :3] += s[:, 0, None, None] * eye
                hs[:, 3:6, 3:6] += s[:, 1, None, None] * eye
                hs[:, :3, 3:6] += s[:, 2, None, None] * eye
                hs[:, 3:6, :3] += s[:, 2, None, None] * eye
        fr = _Frame(a)
        kv = _F * np.matmul(hh, fr.n[:, :, None])[:, :, 0]
        mv = kv @ self._bending
        psi += 0.5 * np.einsum("nk,nk->n", kv, mv)
        c = _F * mv
        ht = np.einsum("nk,nki->ni", c, hh)
        g[:, :6] += fr.grad(ht)
        g[:, 6:] = (c[:, :, None] * fr.n[:, None, :]).reshape(n_pts, 9)
        if hessian:
            gk = np.matmul(hh, fr.dn)  # d (H_k . n) / d a
            dd = _F[:, None] * self._bending * _F[None, :]
            hs[:, :6, :6] += np.matmul(np.swapaxes(gk, 1, 2), np.matmul(dd, gk)) + fr.hess(ht)
            nn = _outer(fr.n, fr.n)
            for k in range(3):
                rk = slice(6 + 3 * k, 9 + 3 * k)
                for m in range(3):
                    hs[:, rk, 6 + 3 * m : 9 + 3 * m] = dd[k, m] * nn
                blk = _outer(fr.n, np.einsum("l,nla->na", dd[k], gk)) + c[:, k, None, None] * fr.dn
                hs[:, rk, :6] = blk
                hs[:, :6, rk] = blk.transpose(0, 2, 1)
        return psi, g, hs

    @staticmethod
    def _moment(fr: _Frame, hv: np.ndarray, hessian: bool):
        """The bending moment ``M_nn = h . n`` on one side of an edge: its value, gradient
        and Hessian with respect to ``(a1, a2, h)``."""
        value = np.einsum("ni,ni->n", hv, fr.n)
        g = np.concatenate([fr.grad(hv), fr.n], axis=1)
        if not hessian:
            return value, g, None
        h = np.zeros((len(hv), 9, 9))
        h[:, :6, :6] = fr.hess(hv)
        h[:, 6:, :6] = fr.dn
        h[:, :6, 6:] = fr.dn.transpose(0, 2, 1)
        return value, g, h

    def _edge(self, loc: np.ndarray, nu: np.ndarray, kappa: np.ndarray, hessian: bool):
        """The energy density on the interior edges, ``<M_nn> theta + kappa theta^2 / 2``,
        with respect to the local variables ``(d1, d2, h)`` of the side that ``nu`` enters
        and of the other (``loc``: ``(N, 6, 3)``)."""
        n_pts = len(loc)
        ap = loc[:, :2].reshape(n_pts, 6) + _E12
        am = loc[:, 3:5].reshape(n_pts, 6) + _E12
        frp, frm = _Frame(ap), _Frame(am)
        gp = nu[:, 0, None] * ap[:, :3] + nu[:, 1, None] * ap[:, 3:]
        gm = nu[:, 0, None] * am[:, :3] + nu[:, 1, None] * am[:, 3:]
        # the kink: [d_n phi] . (n+ + n-)/2, with d_n phi . n = 0 on each side
        theta = 0.5 * (np.einsum("ni,ni->n", gp, frm.n) - np.einsum("ni,ni->n", gm, frp.n))
        gt = np.zeros((n_pts, 18))
        gt[:, :6] = 0.5 * (np.concatenate([nu[:, :1] * frm.n, nu[:, 1:] * frm.n], 1) - frp.grad(gm))
        gt[:, 9:15] = 0.5 * (
            frm.grad(gp) - np.concatenate([nu[:, :1] * frp.n, nu[:, 1:] * frp.n], 1)
        )
        mp, gmp, hmp = self._moment(frp, loc[:, 2], hessian)
        mm, gmm, hmm = self._moment(frm, loc[:, 5], hessian)
        mbar = 0.5 * (mp + mm)
        gmb = 0.5 * np.concatenate([gmp, gmm], axis=1)
        psi = mbar * theta + 0.5 * kappa * theta**2
        grad = theta[:, None] * gmb + (mbar + kappa * theta)[:, None] * gt
        if not hessian:
            return psi, grad, None
        ht = np.zeros((n_pts, 18, 18))
        ht[:, :6, :6] = -0.5 * frp.hess(gm)
        ht[:, 9:15, 9:15] = 0.5 * frm.hess(gp)
        cross = 0.5 * (
            np.concatenate([nu[:, 0, None, None] * frm.dn, nu[:, 1, None, None] * frm.dn], 1)
            - np.concatenate(
                [nu[:, 0, None, None] * frp.dn, nu[:, 1, None, None] * frp.dn], 1
            ).transpose(0, 2, 1)
        )
        ht[:, :6, 9:15] = cross
        ht[:, 9:15, :6] = cross.transpose(0, 2, 1)
        hess = (mbar + kappa * theta)[:, None, None] * ht
        hess[:, :9, :9] += 0.5 * theta[:, None, None] * hmp
        hess[:, 9:, 9:] += 0.5 * theta[:, None, None] * hmm
        cross_g = _outer(gmb, gt)
        hess += cross_g + cross_g.transpose(0, 2, 1) + kappa[:, None, None] * _outer(gt, gt)
        return psi, grad, hess

    def _clamp(self, loc: np.ndarray, nu: np.ndarray, kappa: np.ndarray, hessian: bool):
        """Nitsche's energy density on a clamped end, ``- M_nn theta + kappa theta^2 / 2``
        with ``theta = (d_n phi - nu) . n = - nu . n`` (``loc``: ``(N, 3, 3)``: ``d1, d2,
        h``)."""
        n_pts = len(loc)
        fr = _Frame(loc[:, :2].reshape(n_pts, 6) + _E12)
        v = np.concatenate([nu, np.zeros((n_pts, 1))], axis=1)
        theta = -np.einsum("ni,ni->n", v, fr.n)
        gt = np.zeros((n_pts, 9))
        gt[:, :6] = -fr.grad(v)
        m, gm, hm = self._moment(fr, loc[:, 2], hessian)
        psi = -m * theta + 0.5 * kappa * theta**2
        grad = -theta[:, None] * gm + (kappa * theta - m)[:, None] * gt
        if not hessian:
            return psi, grad, None
        ht = np.zeros((n_pts, 9, 9))
        ht[:, :6, :6] = -fr.hess(v)
        hess = (
            -(_outer(gm, gt) + _outer(gt, gm) + theta[:, None, None] * hm)
            + (kappa * theta - m)[:, None, None] * ht
            + kappa[:, None, None] * _outer(gt, gt)
        )
        return psi, grad, hess

    # -- the energy, the forces and the stiffness of a state
    def _dofs(self, nodes: np.ndarray) -> np.ndarray:
        """The dofs of nodes (``(P, I)``), component by component (``(P, 3 I)``)."""
        size = self.space.size
        return np.concatenate([nodes, nodes + size, nodes + 2 * size], axis=1)

    def _sparse_layout(self):
        """The CSR pattern of the stiffness (``indptr``, ``indices``) and, for each kind of
        points, the slot of each entry of its element blocks in that pattern."""
        n = self.space.n_dofs
        keys = {}
        for kind, pts in self._points.items():
            dofs = self._dofs(pts.element_nodes())
            k = dofs.shape[1]
            keys[kind] = (np.repeat(dofs, k, axis=1).astype(np.int64) * n
                          + np.tile(dofs, (1, k))).ravel()  # fmt: skip
        uniq, inverse = np.unique(np.concatenate(list(keys.values())), return_inverse=True)
        slots, start = {}, 0
        for kind, key in keys.items():
            slots[kind] = inverse[start : start + len(key)]
            start += len(key)
        rows = uniq // n
        indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))].astype(np.int64)
        return indptr, (uniq % n).astype(np.int64), slots, len(uniq)

    def _assemble(self, x: np.ndarray, tangent: bool, membrane: bool = True):
        """The energy, the internal forces and the tangent stiffness of a state (the
        vector of the displacement on the dofs); None where the membrane law has no
        state."""
        sp = self.space
        n = sp.n_dofs
        disp = np.stack([x[: sp.size], x[sp.size : 2 * sp.size], x[2 * sp.size :]], axis=1)
        indptr, indices, slots, nnz = self._layout
        energy = 0.0
        forces = np.zeros(n)
        data = np.zeros(nnz) if tangent else None
        for kind, pts in self._points.items():
            if not len(pts):
                continue
            per, n_nodes = pts.per, pts.nodes.shape[1]
            fe = np.zeros((pts.elements, 3, n_nodes))
            ke = np.zeros((pts.elements, 3, n_nodes, 3, n_nodes)) if tangent else None
            chunk = per * max(1, _CHUNK // per)
            for start in range(0, len(pts), chunk):
                sl = slice(start, min(start + chunk, len(pts)))
                els = slice(sl.start // per, sl.stop // per)
                b = pts.b[sl]
                loc = np.einsum("psi,pic->psc", b, disp[pts.nodes[sl]])
                if kind == "bulk":
                    out = self._bulk(loc, tangent, membrane)
                elif kind == "edges":
                    out = self._edge(loc, pts.normal[sl], pts.kappa[sl], tangent)
                else:
                    out = self._clamp(loc, pts.normal[sl], pts.kappa[sl], tangent)
                if out is None:
                    return None
                psi, g, h = out
                w = pts.weights[sl]
                energy += float(w @ psi)
                s = b.shape[1]
                gl = g.reshape(len(w), s, 3) * w[:, None, None]
                fp = np.einsum("psi,psc->pci", b, gl)
                fe[els] = fp.reshape(-1, per, 3, n_nodes).sum(axis=1)
                if tangent:
                    # K_cd = B^T L_cd B for each pair of components (batched products)
                    hl = h.reshape(len(w), s, 3, s, 3) * w[:, None, None, None, None]
                    lcd = hl.transpose(0, 2, 4, 1, 3)  # (P, c, d, s, t)
                    kp = np.matmul(np.matmul(np.swapaxes(b, 1, 2)[:, None, None], lcd),
                                   b[:, None, None])  # (P, c, d, i, j)  # fmt: skip
                    kp = kp.reshape(-1, per, 3, 3, n_nodes, n_nodes).sum(axis=1)
                    ke[els] = kp.transpose(0, 1, 3, 2, 4)
            el_dofs = self._dofs(pts.element_nodes())
            forces += _vector(el_dofs, fe.reshape(pts.elements, -1), n)
            if tangent:
                data += np.bincount(slots[kind], weights=ke.ravel(), minlength=nnz)
        if not tangent:
            return energy, forces, None
        return energy, forces, csr_matrix((data, indices, indptr), shape=(n, n))

    def energy(self, x: np.ndarray) -> float:
        """The strain energy of a state (N mm): membrane, bending, the kinks across the
        edges and the clamped ends; infinite where the membrane law has no state."""
        out = self._assemble(np.asarray(x, dtype=float), False)
        return math.inf if out is None else out[0]

    def residual(self, x: np.ndarray, tangent: bool = True):
        """The internal forces of a state and its tangent stiffness (None, None where the
        membrane law has no state)."""
        out = self._assemble(np.asarray(x, dtype=float), tangent)
        if out is None:
            return None, None
        return out[1], out[2]

    def force(self, x: np.ndarray) -> float:
        """The pull on the end: the virtual work of the internal forces against
        ``(x/L, 0, 0)`` (N)."""
        r, _ = self.residual(x, tangent=False)
        return float(r @ self.pull())

    def deflection(self, x: np.ndarray) -> float:
        """The largest out-of-plane displacement of a state (mm)."""
        return float(np.abs(x[2 * self.space.size :]).max())

    # -- the path
    def run(self, delta: float, steps: int = 20, *, imperfection: float = 1e-3, sign: int = 1,
            tol: float = 1e-8, max_iter: int = 25, keep: bool = True,
            probes: dict | None = None, at=None, mode=0) -> Path:  # fmt: skip
        """The path up to ``delta`` (mm): a first step at ``Delta_c / 2``, then ``steps``
        geometrically spaced steps from ``1.05 Delta_c`` (equal steps if the threshold lies
        beyond ``delta``). The flat state is broken by a transverse load in the shape of
        the first mode, ``imperfection * h K_b phi`` (the load that would bend the
        unstressed sheet by ``imperfection * h phi``), upwards for ``sign`` +1; the weakly
        nonlinear solution of the plate is the first guess past the threshold and scales
        the next, then a secant predictor; a step that does not converge is halved.
        ``probes``: named pairs of points of the flat sheet (``{name: ((x1, y1), (x2,
        y2))}``) whose tilt, in-plane rotation and lift are recorded at each step
        (:meth:`probe`); ``keep``: the states kept; ``at``: displacements the path also
        stops at (mm, below ``delta``); ``mode``: the buckling mode that breaks the symmetry
        (0: the first; another where modes are nearly equal and the first is not the branch
        sought), ``Delta_c`` then its threshold; or several modes, summed, where nearly
        equal modes stand on separate parts of the sheet that all buckle."""
        sp = self.space
        b = self.buckling(int(np.max(mode)) + 1)
        phi, first, dc = _seed(b, mode, sign, sp.n)
        kt = self.koiter(first)
        nw = 2 * sp.size
        load = np.zeros(sp.n_dofs)
        load[nw:] = imperfection * self.material.thickness * (self.kb @ phi)
        load[self._fixed] = 0.0
        if delta <= 1.05 * dc:
            targets = list(np.linspace(delta / steps, delta, steps))
        else:
            targets = [0.5 * dc, *np.geomspace(1.05 * dc, delta, steps)]
        if at is not None:  # displacements of the path asked for
            targets = sorted(set(targets) | {float(d) for d in at if 0.0 < d < delta})
        x = np.zeros(sp.n_dofs)
        uhat = self.in_plane().displacement.T.ravel()
        probes = dict(probes or {})
        found = {name: {"tilt": [], "rotation": [], "lift": []} for name in probes}

        def record(state):
            for name, (pa, pb) in probes.items():
                for key, value in self.probe(state, pa, pb).items():
                    found[name][key].append(value)

        deltas, forces, defl = [0.0], [0.0], [0.0]
        states, iters = ([x.copy()] if keep else []), [0]
        record(x)

        done, prev, prev_x = 0.0, 0.0, None
        queue = list(targets)
        halvings, jump = 0, False
        while queue:
            stopping.step(done / (delta or 1.0), f"displacement {done:.3g} of {delta:.3g} mm")
            target = queue[0]
            guess = x.copy()
            if prev_x is not None and prev < dc <= done:  # the weakly nonlinear scaling
                a0, a1 = kt.amplitude(done), kt.amplitude(target)
                guess[:nw] += (target - done) * uhat + (a1 * a1 - a0 * a0) * kt.u2.T.ravel()
                guess[nw:] *= a1 / a0 if a0 > 0.0 else 1.0
            elif prev_x is not None and done > prev:  # a secant predictor
                guess = x + (target - done) / (done - prev) * (x - prev_x)
            if done < dc <= target or (prev_x is None and target > dc):
                a = kt.amplitude(target)
                guess = np.zeros(sp.n_dofs)
                guess[:nw] = target * uhat + a * a * kt.u2.T.ravel()
                guess[nw:] = a * phi
            values = target * self._pattern
            # at a fold of the path (a step halved three times), damped steps; after a step
            # that needed them, the whole step again with room for the sheet to snap
            fold = halvings >= 3 or jump
            budget = (10 if jump else 4 if fold else 1) * max_iter
            args = (load, guess, self._fixed, values, tol, budget, fold)
            new, it = _minimize(self._assemble, *args)
            if new is None and not np.allclose(guess, x):
                new, it = _minimize(self._assemble, load, x, *args[2:])
            jump = False
            if new is None:
                halvings += 1
                if halvings > 12:
                    log.warning("kirigami shell: the path stopped at Delta = %.6g mm", done)
                    break
                queue.insert(0, 0.5 * (done + target))
                continue
            queue.pop(0)
            jump = halvings >= 3
            halvings = 0
            prev, prev_x = done, x
            x, done = new, target
            deltas.append(target)
            forces.append(self.force(x))
            defl.append(self.deflection(x))
            iters.append(it)
            record(x)
            log.info("kirigami shell: Delta = %.6g mm in %d iterations, deflection %.4g mm%s",
                     target, it, defl[-1],
                     "".join(f", {n} {found[n]['tilt'][-1]:+.2f} deg" for n in probes))  # fmt: skip
            if keep:
                states.append(x.copy())
        out = Path(np.array(deltas), np.array(forces), np.array(defl), states, iters)
        out.probes = {
            name: {key: np.array(values) for key, values in found[name].items()} for name in probes
        }
        return out

    # -- the state at points
    def position(self, x: np.ndarray, points) -> np.ndarray:
        """The positions in space (``(k, 3)``, mm) of points of the flat sheet
        (``(k, 2)``) in a state: the quadratic interpolation of the displacement in the
        triangle that holds each point."""
        sp = self.space
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        p = sp.nodes[sp.tris]
        if not hasattr(self, "_locator"):
            from scipy.spatial import cKDTree

            jac = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)
            self._locator = (cKDTree(p.mean(axis=1)), np.linalg.inv(jac))
        tree, jinv = self._locator
        near = tree.query(pts, k=min(16, sp.m))[1].reshape(len(pts), -1)

        def barycentric(rows, tris):
            lam12 = np.einsum("kij,kj->ki", jinv[tris], pts[rows] - p[tris, 0])
            return np.concatenate([1.0 - lam12.sum(axis=1, keepdims=True), lam12], axis=1)

        rows = np.repeat(np.arange(len(pts)), near.shape[1])
        lam = barycentric(rows, near.ravel()).reshape(len(pts), -1, 3)
        best = np.argmax(lam.min(axis=2), axis=1)
        tri = near[np.arange(len(pts)), best]
        lam = lam[np.arange(len(pts)), best]
        far = lam.min(axis=1) < -1e-9
        for k in np.flatnonzero(far):  # every triangle, for a point far from the centroids
            every = barycentric(np.full(sp.m, k), np.arange(sp.m))
            tri[k] = int(np.argmax(every.min(axis=1)))
            lam[k] = every[tri[k]]
        if np.any(lam.min(axis=1) < -1e-6):
            raise ValueError("a probe point lies outside the material of the sheet")
        values = _p2_values(lam)  # (k, 6)
        p2 = np.concatenate([sp.tris[tri], sp.n + sp.tri_edges[tri]], axis=1)
        disp = np.stack([x[p2], x[p2 + sp.size], x[p2 + 2 * sp.size]], axis=2)  # (k, 6, 3)
        out = np.einsum("ki,kic->kc", values, disp)
        out[:, :2] += pts
        return out

    def probe(self, x: np.ndarray, a, b) -> dict:
        """The motion of the segment from point ``a`` to point ``b`` of the flat sheet in a
        state: its ``tilt`` out of the plane, its ``rotation`` in the plane (degrees,
        counterclockwise), and the ``lift`` of its middle (mm)."""
        pa, pb, pm = self.position(x, [a, b, 0.5 * (np.asarray(a) + np.asarray(b))])
        d = pb - pa
        ref = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        tilt = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        rotation = math.degrees(
            math.atan2(ref[0] * d[1] - ref[1] * d[0], ref[0] * d[0] + ref[1] * d[1])
        )
        return {"tilt": tilt, "rotation": rotation, "lift": float(pm[2])}

    def fields(self, x: np.ndarray) -> dict:
        """The displacement of a state at the vertices (``u``: ``(n, 3)``) and its
        out-of-plane component (``w``)."""
        sp = self.space
        u = np.stack([x[: sp.n], x[sp.size : sp.size + sp.n], x[2 * sp.size : 2 * sp.size + sp.n]],
                     axis=1)  # fmt: skip
        return {"u": u, "w": u[:, 2].copy()}

    def strain(self, x: np.ndarray) -> np.ndarray:
        """The largest principal strain of each triangle over its two faces, the
        Green-Lagrange membrane strain plus or minus ``h/2`` times the bending strain, at
        the points of the quadrature (``(m,)``): singular at the tips of the cuts, a
        measure to rank designs by rather than to predict their failure."""
        sp = self.space
        pts = self._points["bulk"]
        disp = np.stack([x[: sp.size], x[sp.size : 2 * sp.size], x[2 * sp.size :]], axis=1)
        loc = np.einsum("psi,pic->psc", pts.b, disp[pts.nodes])
        loc[:, 0, 0] += 1.0  # the tangent vectors
        loc[:, 1, 1] += 1.0
        a1, a2 = loc[:, 0], loc[:, 1]
        c11, c22 = np.einsum("ni,ni->n", a1, a1), np.einsum("ni,ni->n", a2, a2)
        e = np.stack([0.5 * (c11 - 1.0), 0.5 * (c22 - 1.0), np.einsum("ni,ni->n", a1, a2)], 1)
        fr = _Frame(loc[:, :2].reshape(len(loc), 6))
        kv = _F * np.einsum("nki,ni->nk", loc[:, 2:], fr.n)
        out = np.full(len(loc), -np.inf)
        for side in (-0.5, 0.5):
            t = e + side * self.material.thickness * kv
            mean, diff = 0.5 * (t[:, 0] + t[:, 1]), 0.5 * (t[:, 0] - t[:, 1])
            out = np.maximum(out, mean + np.hypot(diff, 0.5 * t[:, 2]))
        return out.reshape(sp.m, -1).max(axis=1)
