"""The mechanics of a cut sheet: a thin elastic plate of thickness ``h``, Young's modulus
``E`` and Poisson's ratio ``nu`` (stretching rigidity ``Y = E h``, bending rigidity
``D = E h^3 / 12 (1 - nu^2)``), stretched by a displacement ``Delta`` along ``x``.

:class:`Plate` is the Foppl-von Karman plate: the in-plane displacement ``u`` and the
deflection ``w``, the membrane strain ``eps = sym grad u + grad w (x) grad w / 2`` and the
curvature ``kappa = grad grad w``, the plane-stress laws ``N = Y/(1-nu^2) [(1-nu) eps +
nu tr(eps) I]`` and ``M = D [(1-nu) kappa + nu tr(kappa) I]``. The in-plane displacement
is approximated by quadratic Lagrange elements, the deflection by Morley's quadratic
element (its values at the vertices and its normal slopes at the middles of the edges):
the slope is continuous across the edges in the mean, so that the bending energy is that
of the triangles and no penalty is needed, and the two lips of a cut, whose nodes are
duplicated by the mesh, are free edges of their triangles, along which the sheet folds
freely. :class:`Membrane` is the geometrically exact plane-stress membrane of the sheet
held flat (Green-Lagrange strain; St Venant-Kirchhoff or the compressible neo-Hookean law
``psi = h [mu/2 (tr C - 2 - 2 ln J) + lambda'/2 (ln J)^2]``, ``lambda' = E nu / (1 -
nu^2)``), for the in-plane mechanisms of rotating units, which cannot buckle.

The loading modes (:data:`MODES`): ``clamped`` (the end ``x = 0`` fixed, the end
``x = L`` displaced by ``(Delta, 0)``, neither end deflecting nor rotating), ``roller``
(the ends move only along ``x``, one point pinned across, they do not deflect but rotate
freely), ``biaxial`` (the ends ``x = 0, L`` moved by ``-+Delta/2`` along ``x``, the edges
``y = 0, W`` by ``-+Delta W/2L`` along ``y``, none deflecting). The force is the virtual
work of the internal forces against the field ``(x/L, 0)``: the pull on the end at
equilibrium.

A run (:meth:`Plate.run`) proceeds as in the KiriSMILES engine (Hanakata 2026,
arXiv:2612.00034, Sec. IV E): the linear in-plane problem for a unit displacement (the
membrane forces ``N^`` and the stiffness ``k``), the linear buckling ``K_b phi = Delta
(-K_g(N^)) phi`` (the threshold ``Delta_c``, the critical force ``F_c = k Delta_c``), the
weakly nonlinear expansion about the flat state in the manner of Koiter (the coefficient
``c = K_b / (2 a_4 h^2)`` of ``delta_0^2 = c h^2 (Delta/Delta_c - 1)``), and the
post-buckling path by Newton's method under increasing ``Delta``, the mode as an
imperfection of amplitude ``1e-3 h`` and the expansion as the first guess past the
threshold.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh, splu

from morphogen import stopping

log = logging.getLogger(__name__)

MODES = ("clamped", "roller", "biaxial")
LAWS = ("svk", "neo-hookean")

# Dunavant's rule of degree 4 on the triangle: barycentric points and weights (sum 1)
_A, _B = 0.445948490915965, 0.091576213509771
_QP = np.array([[1 - 2 * _A, _A, _A], [_A, 1 - 2 * _A, _A], [_A, _A, 1 - 2 * _A],
                [1 - 2 * _B, _B, _B], [_B, 1 - 2 * _B, _B], [_B, _B, 1 - 2 * _B]])  # fmt: skip
_QW = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)


@dataclass(frozen=True)
class Material:
    """The sheet: Young's modulus (MPa), Poisson's ratio, thickness (mm) and, for the
    membrane, the law of its stretching (:data:`LAWS`)."""

    young: float = 3500.0
    poisson: float = 0.38
    thickness: float = 0.127
    law: str = "svk"

    def __post_init__(self):
        if self.young <= 0.0 or self.thickness <= 0.0 or not (-1.0 < self.poisson < 0.5):
            raise ValueError("a material needs E > 0, h > 0 and -1 < nu < 1/2")
        if self.law not in LAWS:
            raise ValueError(f"law: one of {', '.join(LAWS)}")

    @property
    def stretching(self) -> float:
        """``Y = E h`` (N/mm)."""
        return self.young * self.thickness

    @property
    def bending(self) -> float:
        """``D = E h^3 / 12 (1 - nu^2)`` (N mm)."""
        return self.young * self.thickness**3 / (12.0 * (1.0 - self.poisson**2))

    def plane(self, rigidity: float) -> np.ndarray:
        """The plane-stress matrix of a rigidity (Voigt, engineering shear)."""
        nu = self.poisson
        return (
            rigidity
            / (1.0 - nu**2)
            * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])
        )


#: The PET sheet of the experiments of Rafsanjani et al. and of the KiriSMILES engine.
PET = Material(3500.0, 0.38, 0.127)


# -- the discretization ---------------------------------------------------------------------


class _Space:
    """The finite elements of a sheet mesh: quadratic Lagrange for ``u`` (the vertices and
    the middles of the edges), Morley for ``w`` (the values at the vertices, the slopes
    along the normal of each edge at its middle), their gradients at the points of the
    quadrature and the curvatures of the Morley functions."""

    def __init__(self, mesh):
        nodes = np.asarray(mesh.nodes, dtype=float)
        tris = np.asarray(mesh.triangles, dtype=np.int64)
        p = nodes[tris]
        cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (
            p[:, 1, 1] - p[:, 0, 1]
        ) * (p[:, 2, 0] - p[:, 0, 0])
        flip = cross < 0.0
        if flip.any():
            tris = tris.copy()
            tris[flip] = tris[flip][:, [0, 2, 1]]
            p = nodes[tris]
            cross = np.abs(cross)
        n, m = len(nodes), len(tris)
        self.nodes, self.tris, self.n, self.m = nodes, tris, n, m
        self.area = 0.5 * cross
        # the edges: local edge k is opposite to vertex k
        local = np.array([[1, 2], [2, 0], [0, 1]])
        pairs = np.sort(tris[:, local].reshape(-1, 2), axis=1)
        keys = pairs[:, 0] * n + pairs[:, 1]
        uniq, inverse = np.unique(keys, return_inverse=True)
        self.edges = np.column_stack([uniq // n, uniq % n])
        self.tri_edges = inverse.reshape(m, 3)
        self.ne = len(self.edges)
        self._edge_index = {int(k): i for i, k in enumerate(uniq)}
        self.size = n + self.ne  # the number of nodes of either field
        # the quadratic Lagrange elements
        j = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)  # (m, 2, 2): columns
        jinv = np.linalg.inv(j)
        grad_l = np.empty((m, 3, 2))
        grad_l[:, 1], grad_l[:, 2] = jinv[:, 0], jinv[:, 1]
        grad_l[:, 0] = -grad_l[:, 1] - grad_l[:, 2]
        q = _QP
        gu = np.empty((m, len(q), 6, 2))
        for i in range(3):
            gu[:, :, i] = (4.0 * q[:, i] - 1.0)[None, :, None] * grad_l[:, None, i]
        for k in range(3):
            a, b = local[k]
            gu[:, :, 3 + k] = 4.0 * (
                q[None, :, a, None] * grad_l[:, None, b] + q[None, :, b, None] * grad_l[:, None, a]
            )
        self.gu = gu
        self.grad_l = grad_l  # (m, 3, 2): the gradients of the barycentric coordinates
        # the second derivatives of the quadratic functions (xx, yy, xy), constant
        hu = np.empty((m, 6, 3))
        for i in range(3):
            g = grad_l[:, i]
            hu[:, i] = 4.0 * np.stack([g[:, 0] ** 2, g[:, 1] ** 2, g[:, 0] * g[:, 1]], -1)
        for k in range(3):
            ga, gb = grad_l[:, local[k, 0]], grad_l[:, local[k, 1]]
            hu[:, 3 + k] = 4.0 * np.stack(
                [2.0 * ga[:, 0] * gb[:, 0], 2.0 * ga[:, 1] * gb[:, 1],
                 ga[:, 0] * gb[:, 1] + ga[:, 1] * gb[:, 0]], -1)  # fmt: skip
        self.hu = hu
        self.weights = self.area[:, None] * _QW[None, :]  # (m, nq)
        self.points = np.einsum("qi,mij->mqj", q, p)
        # the Morley elements, from the monomials of scaled local coordinates
        centre = p.mean(axis=1)
        scale = np.sqrt(2.0 * self.area)
        tangent = nodes[self.edges[:, 1]] - nodes[self.edges[:, 0]]
        normal = (
            np.column_stack([tangent[:, 1], -tangent[:, 0]])
            / np.linalg.norm(tangent, axis=1)[:, None]
        )
        self.normals = normal
        xi = (p - centre[:, None]) / scale[:, None, None]

        def mono(z):
            x, y = z[..., 0], z[..., 1]
            return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)

        def dmono(z):  # d/dx and d/dy, times the scale
            x, y = z[..., 0], z[..., 1]
            zero, one = np.zeros_like(x), np.ones_like(x)
            return np.stack(
                [
                    np.stack([zero, one, zero, 2 * x, y, zero], axis=-1),
                    np.stack([zero, zero, one, zero, x, 2 * y], axis=-1),
                ],
                axis=-2,
            )

        amat = np.empty((m, 6, 6))
        amat[:, :3] = mono(xi)
        mid = 0.5 * (xi[:, local[:, 0]] + xi[:, local[:, 1]])  # (m, 3, 2)
        nrm = normal[self.tri_edges]  # (m, 3, 2)
        amat[:, 3:] = np.einsum("mkd,mkdc->mkc", nrm, dmono(mid)) / scale[:, None, None]
        coef = np.linalg.inv(amat)  # (m, monomial, basis)
        xq = (self.points - centre[:, None]) / scale[:, None, None]
        dq = dmono(xq) / scale[:, None, None, None]  # (m, nq, 2, 6)
        self.gw = np.einsum("mqdk,mkb->mqbd", dq, coef)  # (m, nq, 6, 2)
        self.vw = np.einsum("mqk,mkb->mqb", mono(xq), coef)  # (m, nq, 6): the values
        s2 = scale[:, None] ** 2
        self.hw = np.stack(
            [2.0 * coef[:, 3] / s2, 2.0 * coef[:, 5] / s2, 2.0 * coef[:, 4] / s2], axis=1
        )  # (m, 3, 6)
        # the degrees of freedom: u1, u2 and w on the nodes (vertices, then edges)
        p2 = np.concatenate([tris, n + self.tri_edges], axis=1)  # (m, 6)
        self.dof_u = np.concatenate([p2, self.size + p2], axis=1)  # (m, 12)
        self.dof_w = 2 * self.size + p2  # (m, 6)
        self.dofs = np.concatenate([self.dof_u, self.dof_w], axis=1)  # (m, 18)
        self.n_dofs = 3 * self.size
        # the coordinates of the quadratic nodes
        self.coords = np.concatenate(
            [nodes, 0.5 * (nodes[self.edges[:, 0]] + nodes[self.edges[:, 1]])]
        )

    def edge_ids(self, pairs: np.ndarray) -> np.ndarray:
        """The indices of the edges of node pairs."""
        pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
        return np.array(
            [self._edge_index[int(a) * self.n + int(b)] for a, b in pairs], dtype=np.int64
        )


class _Assembler:
    """The sparse pattern of element matrices over the given element dofs, summed into a
    CSR matrix by a precomputed map."""

    def __init__(self, dofs: np.ndarray, size: int):
        k = dofs.shape[1]
        rows = np.repeat(dofs, k, axis=1).ravel()
        cols = np.tile(dofs, (1, k)).ravel()
        order = np.lexsort((cols, rows))
        r, c = rows[order], cols[order]
        new = np.r_[True, (r[1:] != r[:-1]) | (c[1:] != c[:-1])]
        slot = np.cumsum(new) - 1
        self.map = np.empty(len(rows), dtype=np.int64)
        self.map[order] = slot
        self.indices = c[new].astype(np.int32)
        self.indptr = np.r_[0, np.cumsum(np.bincount(r[new], minlength=size))].astype(np.int32)
        self.nnz = int(slot[-1] + 1) if len(slot) else 0
        self.size = size

    def __call__(self, blocks: np.ndarray) -> csr_matrix:
        data = np.bincount(self.map, weights=blocks.ravel(), minlength=self.nnz)
        return csr_matrix((data, self.indices, self.indptr), shape=(self.size, self.size))


def _vector(dofs: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(dofs.ravel(), weights=values.ravel(), minlength=size)


def _gram(b: np.ndarray, c: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``sum_q w_q b_q^T c_q b_q`` per element: ``b`` ``(m, nq, i, a)``, ``c`` ``(i, j)`` or
    ``(m, nq, i, j)``, ``w`` ``(m, nq)``; ``(m, a, a)``."""
    m, nq, i, a = b.shape
    cb = np.matmul(c, b) * w[:, :, None, None]
    return np.matmul(b.reshape(m, nq * i, a).transpose(0, 2, 1), cb.reshape(m, nq * i, a))


def _factor(matrix):
    """A sparse LU of a symmetric matrix (symmetric mode, then partial pivoting)."""
    try:
        lu = splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        probe = np.ones(matrix.shape[0])
        if np.all(np.isfinite(lu.solve(probe))):
            return lu
    except RuntimeError:
        pass
    return splu(matrix, permc_spec="COLAMD")


# -- the results --------------------------------------------------------------------------------


@dataclass
class InPlane:
    """The flat sheet under a unit displacement: the displacement of the nodes
    (``(size, 2)``), the membrane forces at the points of the quadrature (``(m, nq, 3)``:
    ``N11, N22, N12``, N/mm) and the stiffness ``k`` (N/mm)."""

    displacement: np.ndarray
    forces: np.ndarray
    stiffness: float


@dataclass
class Buckling:
    """The linear buckling of the sheet: the thresholds of its first modes (mm of
    displacement), the modes (Morley vectors, largest value 1 at the vertices, the first
    deflecting upwards), the stiffness ``k`` and the critical force ``F_c = k Delta_c``."""

    thresholds: np.ndarray
    modes: np.ndarray
    stiffness: float

    @property
    def threshold(self) -> float:
        return float(self.thresholds[0])

    @property
    def force(self) -> float:
        return self.stiffness * self.threshold


@dataclass
class Koiter:
    """The weakly nonlinear expansion about the flat state: ``kb`` the bending form on the
    first mode (twice its bending energy), ``a4`` the membrane energy left by the slopes of
    the mode once the in-plane displacement ``u2`` relaxed them, and ``c = kb / (2 a4 h^2)``
    in ``delta_0^2 = c h^2 (Delta/Delta_c - 1)``."""

    c: float
    a4: float
    kb: float
    u2: np.ndarray
    threshold: float
    thickness: float

    def amplitude(self, delta: float) -> float:
        """The largest deflection predicted at ``delta`` (0 below the threshold)."""
        return math.sqrt(max(self.c * self.thickness**2 * (delta / self.threshold - 1.0), 0.0))

    def beta1(self, length: float, width: float) -> float:
        """The prefactor at the threshold of ``(delta_0/b)^2 = beta_1 (Delta - Delta_c)/W``
        for a cut of ``length`` b on a sheet of ``width`` W."""
        return self.c * self.thickness**2 * width / (length**2 * self.threshold)


@dataclass
class Path:
    """A loading path: the displacements, the forces on the pulled end (N), the largest
    deflections (mm), the states (the vectors of the dofs), the number of Newton
    iterations of each step and, for the shell, the motions of its probes (``{name:
    {"tilt", "rotation", "lift": arrays}}``)."""

    delta: np.ndarray
    force: np.ndarray
    deflection: np.ndarray
    states: list = field(default_factory=list)
    iterations: list = field(default_factory=list)
    probes: dict = field(default_factory=dict)


def _group(space: _Space, mesh, kind: int):
    """The vertices and the edges of a group of boundary edges."""
    e = mesh.edges[mesh.edge_kind == kind]
    if not len(e):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.unique(e), space.edge_ids(e)


def _conditions(space: _Space, mesh, mode: str, sign: float = 1.0):
    """The fixed dofs of a loading mode and the values they take for a unit displacement
    (``sign`` -1: the ends pushed together)."""
    sp, L, W = space, float(mesh.length), float(mesh.width)
    size = sp.size
    fixed, value = [], []

    def fix(dofs, v):
        dofs = np.asarray(dofs, dtype=np.int64)
        fixed.append(dofs)
        value.append(np.broadcast_to(np.asarray(v, dtype=float), dofs.shape))

    x0v, x0e = _group(sp, mesh, 1)
    x1v, x1e = _group(sp, mesh, 2)
    if not len(x0v) or not len(x1v):
        raise ValueError("the sheet has no material at one of its ends x = 0, x = L")
    x0 = np.concatenate([x0v, sp.n + x0e])  # the quadratic nodes of the ends
    x1 = np.concatenate([x1v, sp.n + x1e])
    pin = x0[np.argmin(np.abs(sp.coords[x0, 1] - 0.5 * W))]
    if mode == "clamped":
        fix(x0, 0.0), fix(size + x0, 0.0), fix(x1, sign), fix(size + x1, 0.0)
        fix(2 * size + x0v, 0.0), fix(2 * size + x1v, 0.0)  # no deflection
        fix(2 * size + sp.n + x0e, 0.0), fix(2 * size + sp.n + x1e, 0.0)  # no rotation
    elif mode == "roller":
        fix(x0, 0.0), fix(x1, sign), fix([size + pin], 0.0)
        fix(2 * size + x0v, 0.0), fix(2 * size + x1v, 0.0)
    else:  # biaxial
        y0v, y0e = _group(sp, mesh, 3)
        y1v, y1e = _group(sp, mesh, 4)
        fix(x0, -0.5 * sign), fix(x1, 0.5 * sign)
        if len(y0v) and len(y1v):
            fix(size + np.concatenate([y0v, sp.n + y0e]), -0.5 * sign * W / L)
            fix(size + np.concatenate([y1v, sp.n + y1e]), 0.5 * sign * W / L)
        else:
            fix([size + pin], 0.0)
        fix(2 * size + np.concatenate([x0v, x1v, y0v, y1v]), 0.0)
    fixed = np.concatenate(fixed)
    value = np.concatenate([np.asarray(v, dtype=float) for v in value])
    fixed, first = np.unique(fixed, return_index=True)
    return fixed, value[first]


def _newton(residual, x, fixed, values, tol: float, max_iter: int):
    """Newton's method with the dofs ``fixed`` at ``values``: ``residual(x, tangent)``
    returns the internal forces (None where the state is not admissible) and the tangent
    stiffness; a step that does not lower the residual is halved. The state and the
    number of iterations, or None if it did not converge."""
    x = x.copy()
    x[fixed] = values
    free = np.setdiff1d(np.arange(len(x)), fixed)
    r, k = residual(x, True)
    if r is None:
        return None, 0
    scale = np.linalg.norm(r[fixed]) + 1e-300
    for it in range(1, max_iter + 1):
        rf = r[free]
        norm = np.linalg.norm(rf)
        if not np.isfinite(norm):
            return None, it
        try:
            dx = _factor(k[free][:, free].tocsc()).solve(-rf)
        except RuntimeError:
            return None, it
        if not np.all(np.isfinite(dx)):
            return None, it
        step = 1.0
        for _ in range(8):
            trial = x.copy()
            trial[free] += step * dx
            rt, _ = residual(trial, False)
            if rt is not None and np.linalg.norm(rt[free]) < max(norm, 1e-300) * (1.0 + 1e-6):
                break
            step *= 0.5
        if rt is None:
            return None, it
        x = trial
        r, k = residual(x, True)
        scale = max(scale, np.linalg.norm(r[fixed]))
        if np.linalg.norm(r[free]) <= tol * scale and step * np.abs(dx).max() <= 1e-6 * max(
            1e-3, np.abs(x).max()
        ):
            return x, it
    if np.linalg.norm(r[free]) <= 10.0 * tol * scale:
        return x, max_iter
    return None, max_iter


def _minimize(assemble, load, x, fixed, values, tol: float, max_iter: int,
              damped: bool = False):  # fmt: skip
    """Newton's method on the potential ``energy(x) - load . x`` with the dofs ``fixed``
    at ``values``: ``assemble(x, tangent)`` returns the energy, the internal forces and
    the tangent stiffness (None where the state is not admissible). A step must lower the
    potential (Armijo's condition) or, where it is not a descent direction, the residual;
    otherwise it is halved. With ``damped``, where no halving helps (near a fold of the
    path, or past it, where the sheet snaps), the step is damped in the manner of Levenberg
    and Marquardt,
    ``(K + lambda D) dx = -r`` with ``D`` the diagonal of ``K``, ``lambda`` raised until
    the potential falls and lowered again after: a descent that slides to the next
    minimum. The state and the number of iterations, or None if it did not converge."""
    x = x.copy()
    x[fixed] = values
    free = np.setdiff1d(np.arange(len(x)), fixed)
    out = assemble(x, True)
    if out is None:
        return None, 0
    energy, r, k = out
    energy, r = energy - load @ x, r - load
    scale = np.linalg.norm(r[fixed]) + 1e-300
    damping = 0.0
    for it in range(1, max_iter + 1):
        rf = r[free]
        norm = np.linalg.norm(rf)
        if not np.isfinite(norm):
            return None, it
        kff = k[free][:, free].tocsc()
        accepted = None
        while accepted is None:
            matrix = kff
            if damping > 0.0:
                matrix = (kff + diags(damping * (np.abs(kff.diagonal()) + 1e-300))).tocsc()
            try:
                dx = _factor(matrix).solve(-rf)
            except RuntimeError:
                dx = None
            if dx is not None and np.all(np.isfinite(dx)):
                slope = float(rf @ dx)
                step = 1.0
                for _ in range(12 if damping == 0.0 else 1):  # damped: the whole step
                    trial = x.copy()
                    trial[free] += step * dx
                    res = assemble(trial, False)
                    if res is not None:
                        et, rt = res[0] - load @ trial, res[1] - load
                        if slope < 0.0:
                            ok = et <= energy + 1e-4 * step * slope + 1e-11 * abs(energy)
                        elif damping == 0.0:
                            ok = np.linalg.norm(rt[free]) < norm
                        else:
                            ok = et < energy
                        if ok:
                            accepted = trial
                            break
                    step *= 0.5
            if accepted is None:
                if not damped:
                    return None, it
                damping = 1e-6 if damping == 0.0 else 10.0 * damping
                if damping > 1e3:
                    return None, it
        increment = np.abs(accepted[free] - x[free]).max()
        x = accepted
        damping = 0.0 if damping <= 1e-6 else 0.1 * damping
        out = assemble(x, True)
        if out is None:
            return None, it
        energy, r, k = out
        energy, r = energy - load @ x, r - load
        scale = max(scale, np.linalg.norm(r[fixed]))
        if (
            damping == 0.0
            and np.linalg.norm(r[free]) <= tol * scale
            and increment <= 1e-6 * max(1e-3, np.abs(x).max())
        ):
            return x, it
    if np.linalg.norm(r[free]) <= 10.0 * tol * scale:
        return x, max_iter
    return None, max_iter


def _seed(buckling, mode, sign: int, vertices: int):
    """The shape that breaks the symmetry of a path: a buckling mode (``mode``), or the sum
    of several (a sequence), its largest value at the vertices ``sign``; the mode of the
    smallest threshold among them, and that threshold."""
    modes = (int(mode),) if np.ndim(mode) == 0 else tuple(int(k) for k in mode)
    phi = np.sum([buckling.modes[:, k] for k in modes], axis=0)
    peak = phi[:vertices][np.argmax(np.abs(phi[:vertices]))]
    phi = sign * phi / (peak if peak != 0.0 else 1.0)
    first = min(modes, key=lambda k: buckling.thresholds[k])
    return phi, first, float(buckling.thresholds[first])


# -- the plate ------------------------------------------------------------------------------------


class Plate:
    """The Foppl-von Karman plate of a cut sheet (a :class:`~morphogen.kirigami.mesh.SheetMesh`)
    of a :class:`Material`, under a loading ``mode`` (:data:`MODES`); ``compress``: the ends
    pushed together by ``Delta`` instead of pulled apart (the force then the push).

    The dofs: ``u1``, ``u2`` then ``w`` on the ``size`` nodes of the quadratic fields (the
    vertices, then the middles of the edges); the Morley dof of an edge is the slope along
    its normal (``_Space.normals``)."""

    def __init__(
        self, mesh, material: Material = PET, mode: str = "clamped", *, compress: bool = False
    ):
        if mode not in MODES:
            raise ValueError(f"mode: one of {', '.join(MODES)}")
        self.mesh, self.material, self.mode, self.compress = mesh, material, mode, compress
        self.space = sp = _Space(mesh)
        self.length, self.width = float(mesh.length), float(mesh.width)
        self.cm = material.plane(material.stretching)
        # the moments D [(1 - nu) k + nu tr(k) I], D = E h^3 / 12 (1 - nu^2)
        self.dm = material.plane(material.young * material.thickness**3 / 12.0)
        self._full = _Assembler(sp.dofs, sp.n_dofs)
        self._uu = _Assembler(sp.dof_u, 2 * sp.size)
        self._ww = _Assembler(sp.dof_w - 2 * sp.size, sp.size)
        kb = sp.area[:, None, None] * np.matmul(sp.hw.transpose(0, 2, 1), np.matmul(self.dm, sp.hw))
        self._kb_blocks = kb
        self.kb = self._ww(kb)
        self._wgrad = sp.gw  # the gradients of the deflection's functions (m, nq, 6, 2)
        self._bu = self._membrane_b()
        self._fixed, self._pattern = _conditions(sp, mesh, mode, -1.0 if compress else 1.0)
        self._free = np.setdiff1d(np.arange(sp.n_dofs), self._fixed)
        self._inplane = self._buckling = None
        self._koiters = {}

    def _membrane_b(self) -> np.ndarray:
        """``B_u`` at the points of the quadrature: ``(m, nq, 3, 12)``."""
        g = self.space.gu
        m, nq = g.shape[:2]
        b = np.zeros((m, nq, 3, 12))
        b[:, :, 0, :6] = g[..., 0]
        b[:, :, 1, 6:] = g[..., 1]
        b[:, :, 2, :6] = g[..., 1]
        b[:, :, 2, 6:] = g[..., 0]
        return b

    # the pull
    def pull(self) -> np.ndarray:
        """The virtual field of the force, ``(x/L, 0)`` (``(-x/L, 0)`` in compression), on
        the dofs."""
        v = np.zeros(self.space.n_dofs)
        v[: self.space.size] = (
            self.space.coords[:, 0] / self.length * (-1.0 if self.compress else 1.0)
        )
        return v

    def _solve(self, matrix: csr_matrix, rhs: np.ndarray, free: np.ndarray) -> np.ndarray:
        sub = matrix[free][:, free].tocsc()
        try:
            lu = _factor(sub)
        except RuntimeError as exc:
            raise RuntimeError(
                "the sheet is not held (loose pieces?): its stiffness is singular"
            ) from exc
        return lu.solve(rhs)

    # -- the linear analyses
    def in_plane(self) -> InPlane:
        """The linear plane-stress problem of the flat sheet under a unit displacement."""
        if self._inplane is not None:
            return self._inplane
        sp = self.space
        bu = self._bu
        kuu = self._uu(_gram(bu, self.cm, sp.weights))
        nu = 2 * sp.size
        fixed = self._fixed[self._fixed < nu]
        values = self._pattern[self._fixed < nu]
        free = np.setdiff1d(np.arange(nu), fixed)
        u = np.zeros(nu)
        u[fixed] = values
        rhs = -(kuu[free][:, fixed] @ values)
        u[free] = self._solve(kuu, rhs, free)
        ue = u[sp.dof_u]
        strain = np.einsum("mqia,ma->mqi", bu, ue)
        forces = strain @ self.cm.T
        k = float(self.pull()[:nu] @ (kuu @ u))
        self._kuu = kuu
        self._inplane = InPlane(u.reshape(2, -1).T, forces, k)
        return self._inplane

    def geometric(self, forces: np.ndarray) -> csr_matrix:
        """The geometric stiffness of membrane forces (``(m, nq, 3)``) on the deflection."""
        sp = self.space
        nmat = np.stack([np.stack([forces[..., 0], forces[..., 2]], -1),
                         np.stack([forces[..., 2], forces[..., 1]], -1)], -2)  # fmt: skip
        return self._ww(_gram(self._wgrad.transpose(0, 1, 3, 2), nmat, sp.weights))

    def _w_fixed(self) -> np.ndarray:
        nu = 2 * self.space.size
        return self._fixed[self._fixed >= nu] - nu

    def buckling(self, modes: int = 4) -> Buckling:
        """The linear buckling under stretching: ``K_b phi = Delta (-K_g(N^)) phi``, the
        smallest positive ``Delta`` first (raises if the sheet does not buckle in tension:
        an uncut sheet, a sheet whose cuts leave no compression)."""
        if self._buckling is not None and self._buckling.modes.shape[1] >= modes:
            return self._buckling
        ip = self.in_plane()
        sp = self.space
        kg = self.geometric(ip.forces)
        free = np.setdiff1d(np.arange(sp.size), self._w_fixed())
        a = (-kg)[free][:, free]
        m = self.kb[free][:, free].tocsc()
        k = min(modes, len(free) - 2)
        lu = _factor(m)
        from scipy.sparse.linalg import LinearOperator

        minv = LinearOperator(m.shape, matvec=lu.solve, dtype=float)
        mu, vec = eigsh(a, k=k, M=m, Minv=minv, which="LA", tol=1e-10)
        keep = mu > 1e-12 * np.abs(mu).max(initial=0.0)
        if not keep.any():
            raise ValueError(
                "the sheet does not buckle when stretched: no membrane force is compressive enough"
            )
        order = np.argsort(-mu[keep])
        thresholds = 1.0 / mu[keep][order]
        vec = vec[:, keep][:, order]
        out = np.zeros((sp.size, vec.shape[1]))
        out[free] = vec
        for j in range(out.shape[1]):
            v = out[: sp.n, j]
            peak = v[np.argmax(np.abs(v))]
            out[:, j] /= peak if peak != 0 else 1.0
        self._buckling = Buckling(thresholds, out, ip.stiffness)
        return self._buckling

    def koiter(self, mode: int = 0) -> Koiter:
        """The coefficient ``c`` of the post-buckling amplitude at the threshold of a
        buckling ``mode`` (0: the first)."""
        if mode in self._koiters:
            return self._koiters[mode]
        b = self.buckling(mode + 1)
        phi = b.modes[:, mode]
        sp = self.space
        g = np.einsum("mqai,ma->mqi", self._wgrad, phi[sp.dof_w - 2 * sp.size])
        ew = np.stack([0.5 * g[..., 0] ** 2, 0.5 * g[..., 1] ** 2, g[..., 0] * g[..., 1]], -1)
        f = _vector(
            sp.dof_u,
            np.einsum("mq,mqia,ij,mqj->ma", sp.weights, self._bu, self.cm, ew),
            2 * sp.size,
        )
        c0 = float(np.einsum("mq,mqi,ij,mqj->", sp.weights, ew, self.cm, ew))
        nu = 2 * sp.size
        free = np.setdiff1d(np.arange(nu), self._fixed[self._fixed < nu])
        u2 = np.zeros(nu)
        u2[free] = self._solve(self._kuu, -f[free], free)
        a4 = c0 + float(u2 @ f)
        kb = float(phi @ (self.kb @ phi))
        h = self.material.thickness
        found = Koiter(
            kb / (2.0 * a4 * h * h), a4, kb, u2.reshape(2, -1).T, float(b.thresholds[mode]), h
        )
        self._koiters[mode] = found
        return found

    # -- the nonlinear problem
    def _state(self, x: np.ndarray, w0: np.ndarray):
        sp = self.space
        ue, we, w0e = x[sp.dof_u], x[sp.dof_w], w0[sp.dof_w - 2 * sp.size]
        grad_u = np.einsum("mqia,ma->mqi", self._bu, ue)  # the linear strain (Voigt)
        g = np.einsum("mqai,ma->mqi", sp.gw, we)
        g0 = np.einsum("mqai,ma->mqi", sp.gw, w0e)
        gx, gy, hx, hy = g[..., 0], g[..., 1], g0[..., 0], g0[..., 1]
        e = grad_u + np.stack([0.5 * (gx**2 - hx**2), 0.5 * (gy**2 - hy**2), gx * gy - hx * hy], -1)
        return e, g, we - w0e

    def energy(self, x: np.ndarray, w0: np.ndarray | None = None) -> float:
        """The total energy of a state (N mm)."""
        sp = self.space
        w0 = np.zeros(sp.size) if w0 is None else w0
        e, _, dw = self._state(x, w0)
        membrane = 0.5 * np.einsum("mq,mqi,ij,mqj->", sp.weights, e, self.cm, e)
        return float(membrane + 0.5 * np.einsum("ma,mab,mb->", dw, self._kb_blocks, dw))

    def residual(self, x: np.ndarray, w0: np.ndarray, tangent: bool = True):
        """The internal forces of a state, and its tangent stiffness."""
        sp = self.space
        e, g, dw = self._state(x, w0)
        n = e @ self.cm.T
        gw = sp.gw
        bw = np.stack(
            [
                g[..., 0, None] * gw[..., 0],
                g[..., 1, None] * gw[..., 1],
                g[..., 0, None] * gw[..., 1] + g[..., 1, None] * gw[..., 0],
            ],
            axis=2,
        )
        b = np.concatenate([self._bu, bw], axis=3)  # (m, nq, 3, 18)
        re = np.einsum("mq,mqia,mqi->ma", sp.weights, b, n)
        re[:, 12:] += np.einsum("mab,mb->ma", self._kb_blocks, dw)
        r = _vector(sp.dofs, re, sp.n_dofs)
        if not tangent:
            return r, None
        ke = _gram(b, self.cm, sp.weights)
        nmat = np.stack(
            [np.stack([n[..., 0], n[..., 2]], -1), np.stack([n[..., 2], n[..., 1]], -1)], -2
        )
        ke[:, 12:, 12:] += _gram(gw.transpose(0, 1, 3, 2), nmat, sp.weights) + self._kb_blocks
        return r, self._full(ke)

    def _newton(self, x, w0, delta, tol, max_iter, damped=False):
        def assemble(y, tangent):
            r, k = self.residual(y, w0, tangent)
            return self.energy(y, w0), r, k

        load = np.zeros(self.space.n_dofs)
        values = delta * self._pattern
        return _minimize(assemble, load, x, self._fixed, values, tol, max_iter, damped)

    def deflection(self, x: np.ndarray) -> float:
        """The largest deflection of a state, at the vertices (mm)."""
        sp = self.space
        return float(np.abs(x[2 * sp.size : 2 * sp.size + sp.n]).max())

    def force(self, x: np.ndarray, w0: np.ndarray | None = None) -> float:
        """The pull on the end: the virtual work of the internal forces against
        ``(x/L, 0)`` (N)."""
        w0 = np.zeros(self.space.size) if w0 is None else w0
        r, _ = self.residual(x, w0, tangent=False)
        return float(r @ self.pull())

    def run(self, delta: float, steps: int = 20, *, imperfection: float = 1e-3, sign: int = 1,
            tol: float = 1e-8, max_iter: int = 25, keep: bool = True,
            at=None, mode=0) -> Path:  # fmt: skip
        """The post-buckling path up to ``delta`` (mm): a first step at ``Delta_c / 2``, then
        ``steps`` geometrically spaced steps from ``1.05 Delta_c`` (equal steps if the
        threshold lies beyond ``delta``); the first mode, deflecting upwards (``sign``
        +1) or downwards (-1), as an imperfection of amplitude ``imperfection * h``, and the
        weakly nonlinear solution as the first guess past the threshold; a step that does
        not converge is halved. ``keep``: the states kept; ``at``: displacements the path
        also stops at (mm, below ``delta``); ``mode``: the buckling mode that breaks the
        symmetry (0: the first; another where modes are nearly equal and the first is not
        the branch sought), ``Delta_c`` then its threshold; or several modes, summed, where
        nearly equal modes stand on separate parts of the sheet that all buckle."""
        sp = self.space
        b = self.buckling(int(np.max(mode)) + 1)
        phi, first, dc = _seed(b, mode, sign, sp.n)
        kt = self.koiter(first)
        w0 = imperfection * self.material.thickness * phi
        if delta <= 1.05 * dc:
            targets = list(np.linspace(delta / steps, delta, steps))
        else:
            targets = [0.5 * dc, *np.geomspace(1.05 * dc, delta, steps)]
        if at is not None:  # displacements of the path asked for
            targets = sorted(set(targets) | {float(d) for d in at if 0.0 < d < delta})
        x = np.zeros(sp.n_dofs)
        x[2 * sp.size :] = w0
        uhat = self.in_plane().displacement.T.ravel()
        out = Path(np.zeros(0), np.zeros(0), np.zeros(0))
        deltas, forces, defl = [0.0], [0.0], [self.deflection(x)]
        states, iters = ([x.copy()] if keep else []), [0]
        done, prev, prev_x = 0.0, 0.0, None
        queue = list(targets)
        halvings = 0
        while queue:
            stopping.step(done / (delta or 1.0), f"displacement {done:.3g} of {delta:.3g} mm")
            target = queue[0]
            guess = x.copy()
            if prev_x is not None and done > prev:  # a secant predictor
                guess = x + (target - done) / (done - prev) * (x - prev_x)
            if done < dc <= target or (prev_x is None and target > dc):
                a = kt.amplitude(target)
                guess = np.zeros(sp.n_dofs)
                guess[: 2 * sp.size] = target * uhat + a * a * kt.u2.T.ravel()
                guess[2 * sp.size :] = w0 + a * phi
            fold = halvings >= 3  # a fold of the path: damped steps, room for a snap
            budget = 4 * max_iter if fold else max_iter
            new, it = self._newton(guess, w0, target, tol, budget, fold)
            if new is None and not np.allclose(guess, x):
                new, it = self._newton(x, w0, target, tol, budget, fold)
            if new is None:
                halvings += 1
                if halvings > 12:
                    log.warning("kirigami plate: the path stopped at Delta = %.6g mm", done)
                    break
                queue.insert(0, 0.5 * (done + target))
                continue
            queue.pop(0)
            halvings = 0
            prev, prev_x = done, x
            x, done = new, target
            deltas.append(target)
            log.info("kirigami plate: Delta = %.6g mm in %d iterations", target, it)
            forces.append(self.force(x, w0))
            defl.append(self.deflection(x))
            iters.append(it)
            if keep:
                states.append(x.copy())
        out.delta, out.force, out.deflection = np.array(deltas), np.array(forces), np.array(defl)
        out.states, out.iterations = states, iters
        return out

    def fields(self, x: np.ndarray) -> dict:
        """The fields of a state at the vertices: the in-plane displacement ``u``
        (``(n, 2)``) and the deflection ``w`` (``(n,)``)."""
        sp = self.space
        u = x[: 2 * sp.size].reshape(2, -1).T[: sp.n]
        return {"u": u, "w": x[2 * sp.size : 2 * sp.size + sp.n].copy()}

    def strain(self, x: np.ndarray, w0: np.ndarray | None = None) -> np.ndarray:
        """The largest principal strain of each triangle over its two faces, the membrane
        strain plus or minus ``h/2`` times the curvature, at the points of the
        quadrature (``(m,)``): singular at the tips of the cuts, a measure to rank
        designs by rather than to predict their failure."""
        sp = self.space
        w0 = np.zeros(sp.size) if w0 is None else w0
        e, _, dw = self._state(x, w0)
        kappa = np.einsum("mia,ma->mi", sp.hw, dw)[:, None, :]
        out = np.full(sp.m, -np.inf)
        for side in (-0.5, 0.5):
            t = e + side * self.material.thickness * kappa
            mean, diff = 0.5 * (t[..., 0] + t[..., 1]), 0.5 * (t[..., 0] - t[..., 1])
            out = np.maximum(out, (mean + np.hypot(diff, 0.5 * t[..., 2])).max(axis=1))
        return out

    def summary(self) -> dict:
        """The linear analyses: the stiffness, the threshold, the critical force, the
        ratio of the first two thresholds and the coefficient ``c``."""
        b = self.buckling(2)
        out = {"stiffness": b.stiffness, "threshold": b.threshold, "force": b.force}
        if len(b.thresholds) > 1:
            out["second"] = float(b.thresholds[1] / b.thresholds[0])
        out["c"] = self.koiter().c
        return out


# -- the membrane ---------------------------------------------------------------------------------


def _jacobian(f: np.ndarray) -> np.ndarray:
    """``J = det F`` of the deformation gradients ``(..., 2, 2)``."""
    return f[..., 0, 0] * f[..., 1, 1] - f[..., 0, 1] * f[..., 1, 0]


class Membrane:
    """The geometrically exact plane-stress membrane of a cut sheet held flat (no
    deflection, no bending): ``F = I + grad u``, the Green-Lagrange strain, the law of the
    material (St Venant-Kirchhoff or neo-Hookean), under a loading ``mode``."""

    def __init__(self, mesh, material: Material = PET, mode: str = "biaxial"):
        if mode not in MODES:
            raise ValueError(f"mode: one of {', '.join(MODES)}")
        self.space = sp = _Space(mesh)
        self.mesh, self.material, self.mode = mesh, material, mode
        self.length, self.width = float(mesh.length), float(mesh.width)
        fixed, pattern = _conditions(sp, mesh, mode)
        nu = 2 * sp.size
        keep = fixed < nu
        self._fixed, self._pattern = fixed[keep], pattern[keep]
        self._uu = _Assembler(sp.dof_u, nu)
        h, e, nuv = material.thickness, material.young, material.poisson
        self.mu = h * e / (2.0 * (1.0 + nuv))
        self.lam = h * e * nuv / (1.0 - nuv**2)

    def _stress(self, f: np.ndarray):
        """The second Piola-Kirchhoff membrane stress and its tangent at the deformation
        gradients ``f`` (``(..., 2, 2)``)."""
        c = np.einsum("...ki,...kj->...ij", f, f)
        eye = np.eye(2)
        if self.material.law == "svk":
            e = 0.5 * (c - eye)
            tr = e[..., 0, 0] + e[..., 1, 1]
            s = self.lam * tr[..., None, None] * eye + 2.0 * self.mu * e
            tangent = self.lam * np.einsum("ij,kl->ijkl", eye, eye) + self.mu * (
                np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
            )
            tangent = np.broadcast_to(tangent, (*c.shape[:-2], 2, 2, 2, 2))
            return s, tangent
        det = c[..., 0, 0] * c[..., 1, 1] - c[..., 0, 1] * c[..., 1, 0]
        if np.any(_jacobian(f) <= 0.0):  # an inverted triangle: no state of the material
            return None, None
        ci = np.stack(
            [
                np.stack([c[..., 1, 1], -c[..., 0, 1]], -1),
                np.stack([-c[..., 1, 0], c[..., 0, 0]], -1),
            ],
            -2,
        )
        ci = ci / det[..., None, None]
        lnj = 0.5 * np.log(det)
        s = self.mu * (eye - ci) + self.lam * lnj[..., None, None] * ci
        tangent = self.lam * np.einsum("...ij,...kl->...ijkl", ci, ci) + (self.mu - self.lam * lnj)[
            ..., None, None, None, None
        ] * (np.einsum("...ik,...jl->...ijkl", ci, ci) + np.einsum("...il,...jk->...ijkl", ci, ci))
        return s, tangent

    def _gradients(self, x: np.ndarray) -> np.ndarray:
        sp = self.space
        ue = x[sp.dof_u].reshape(sp.m, 2, 6)
        return np.eye(2) + np.einsum("mca,mqaj->mqcj", ue, sp.gu)

    def energy(self, x: np.ndarray) -> float:
        f = self._gradients(x)
        c = np.einsum("...ki,...kj->...ij", f, f)
        if self.material.law == "svk":
            e = 0.5 * (c - np.eye(2))
            tr = e[..., 0, 0] + e[..., 1, 1]
            psi = 0.5 * self.lam * tr**2 + self.mu * np.einsum("...ij,...ij->...", e, e)
        else:
            if np.any(_jacobian(f) <= 0.0):
                return math.inf
            lnj = np.log(_jacobian(f))
            psi = (
                0.5 * self.mu * (c[..., 0, 0] + c[..., 1, 1] - 2.0 - 2.0 * lnj)
                + 0.5 * self.lam * lnj**2
            )
        return float(np.einsum("mq,mq->", self.space.weights, psi))

    def residual(self, x: np.ndarray, tangent: bool = True):
        sp = self.space
        f = self._gradients(x)
        s, cc = self._stress(f)
        if s is None:
            return None, None
        p = np.einsum("...ik,...kj->...ij", f, s)
        re = np.einsum("mq,mqcj,mqaj->mca", sp.weights, p, sp.gu).reshape(sp.m, 12)
        r = _vector(sp.dof_u, re, 2 * sp.size)
        if not tangent:
            return r, None
        a = np.einsum(
            "...ik,...jl->...ijkl", np.broadcast_to(np.eye(2), f.shape), s
        )  # d_ik S_jl  (i,j,k,l)
        a = a + np.einsum("...im,...kn,...mjnl->...ijkl", f, f, cc)
        ke = np.einsum(
            "mq,mqaj,mqijkl,mqbl->miakb", sp.weights, sp.gu, a, sp.gu, optimize=True
        ).reshape(sp.m, 12, 12)
        return r, self._uu(ke)

    def force(self, x: np.ndarray) -> float:
        r, _ = self.residual(x, tangent=False)
        return float(r[: self.space.size] @ (self.space.coords[:, 0] / self.length))

    def run(self, delta: float, steps: int = 20, *, tol: float = 1e-8, max_iter: int = 30,
            keep: bool = True) -> Path:  # fmt: skip
        """The path in equal steps up to ``delta`` (mm), a step that does not converge
        halved."""
        sp = self.space
        x = np.zeros(2 * sp.size)
        deltas, forces, iters, states = [0.0], [0.0], [0], ([x.copy()] if keep else [])
        queue = list(np.linspace(delta / steps, delta, steps))
        done, prev, prev_x, halvings = 0.0, 0.0, None, 0
        while queue:
            stopping.step(done / (delta or 1.0), f"displacement {done:.3g} of {delta:.3g} mm")
            target = queue[0]
            guess = x.copy()
            if prev_x is not None and done > prev:
                guess = x + (target - done) / (done - prev) * (x - prev_x)
            else:
                guess = x * (target / done) if done > 0 else x.copy()
            new, it = self._newton(guess, target, tol, max_iter)
            if new is None and not np.allclose(guess, x):
                new, it = self._newton(x, target, tol, max_iter)
            if new is None:
                halvings += 1
                if halvings > 12:
                    log.warning("kirigami membrane: the path stopped at Delta = %.6g mm", done)
                    break
                queue.insert(0, 0.5 * (done + target))
                continue
            queue.pop(0)
            halvings = 0
            prev, prev_x = done, x
            x, done = new, target
            deltas.append(target)
            log.info("kirigami membrane: Delta = %.6g mm in %d iterations", target, it)
            forces.append(self.force(x))
            iters.append(it)
            if keep:
                states.append(x.copy())
        zeros = np.zeros(len(deltas))
        return Path(np.array(deltas), np.array(forces), zeros, states, iters)

    def _newton(self, x, delta, tol, max_iter):
        return _newton(self.residual, x, self._fixed, delta * self._pattern, tol, max_iter)


# -- a run --------------------------------------------------------------------------------------


@dataclass
class Run:
    """A simulation of a design: the mesh, the model (:class:`Plate`,
    :class:`~morphogen.kirigami.shell.Shell` or :class:`Membrane`), its linear analyses
    (``linear``: stiffness, threshold, force, second, c; empty for the membrane) and its
    path (``None`` for a linear run)."""

    mesh: object
    model: object
    linear: dict
    path: Path | None = None

    def table(self) -> list[dict]:
        """The path as rows: displacement, force, largest deflection, and the tilt, the
        in-plane rotation (degrees) and the lift (mm) of each probe of the shell
        (``<name>_tilt``, ``<name>_rotation``, ``<name>_lift``)."""
        if self.path is None:
            return []
        rows = [
            {"delta": float(d), "force": float(f), "deflection": float(w)}
            for d, f, w in zip(self.path.delta, self.path.force, self.path.deflection, strict=True)
        ]
        for name, found in self.path.probes.items():
            for key, values in found.items():
                for row, value in zip(rows, values, strict=True):
                    row[f"{name}_{key}"] = float(value)
        return rows


#: The models of the bending sheet: the Foppl-von Karman plate, the Kirchhoff-Love shell
MODELS = ("plate", "shell")


def simulate(design, length: float | None = None, width: float | None = None, *,
             material: Material = PET, mode: str = "clamped", delta: float | None = None,
             steps: int = 20, in_plane: bool = False, sign: int = 1, h_cut: float | None = None,
             h_far: float | None = None, mesh=None, keep: bool = False, model: str = "plate",
             penalty: float = 10.0, probes: dict | None = None) -> Run:  # fmt: skip
    """Simulates a design (a string, a :class:`~morphogen.kirigami.notation.Design` or
    :class:`~morphogen.kirigami.notation.Pattern`) on a sheet of ``length`` x ``width``
    (mm) of a :class:`Material` under a loading ``mode``: its linear analyses, then, given
    ``delta`` (mm), its path in ``steps`` steps, the deflection upwards for ``sign`` +1.
    ``model``: ``plate``, the Foppl-von Karman plate (moderate rotations), or ``shell``,
    the geometrically exact Kirchhoff-Love shell (:class:`~morphogen.kirigami.shell.
    Shell`, of interior ``penalty`` alpha; ``probes``: named segments of the flat sheet,
    ``{name: ((x1, y1), (x2, y2))}`` in mm, whose tilt, rotation and lift are recorded);
    ``in_plane``: the geometrically exact membrane held flat instead. ``h_cut``,
    ``h_far``: the sizes of the mesh (:func:`~morphogen.kirigami.mesh.mesh_sheet`), or a
    ``mesh`` already made."""
    from morphogen.kirigami.mesh import mesh_sheet

    if model not in MODELS:
        raise ValueError(f"model: one of {', '.join(MODELS)}")
    if probes and (model != "shell" or in_plane):
        raise ValueError("probes are recorded by the shell (model='shell')")
    if mesh is None:
        mesh = mesh_sheet(design, length, width, h_cut=h_cut, h_far=h_far)
    if in_plane:
        engine = Membrane(mesh, material, mode)
        path = engine.run(delta, steps, keep=keep) if delta is not None else None
        return Run(mesh, engine, {}, path)
    if model == "shell":
        from morphogen.kirigami.shell import Shell

        engine = Shell(mesh, material, mode, penalty=penalty)
        linear = engine.summary()
        path = None
        if delta is not None:
            path = engine.run(delta, steps, sign=sign, keep=keep, probes=probes)
        return Run(mesh, engine, linear, path)
    engine = Plate(mesh, material, mode)
    linear = engine.summary()
    path = engine.run(delta, steps, sign=sign, keep=keep) if delta is not None else None
    return Run(mesh, engine, linear, path)
