"""The mixed finite elements of generalized continua, in plane strain and in space.

The displacement ``u`` is interpolated on the six nodes of quadratic triangles (plane
strain, :class:`~morphogen.mesh.triangles.TriMesh`) or on the ten nodes of quadratic
tetrahedra (:class:`~morphogen.mesh.tetra.TetMesh`), the ``n_g`` generalized degrees of
freedom on their corners: one order lower, so that the relative deformations ``∇u - χ``
(or ``e`` of the Cosserat continuum, ``ε - ψ`` of the relaxed strain gradient) can vanish,
as in :mod:`morphogen.micromorphic.space`, whose numbering of the degrees of freedom (node by
node: ``u``, then the generalized ones on a corner) and sparse assembly this module extends
to triangles. Six-node triangles may be curved (isoparametric for ``u``; the linear
functions of the corners follow the same map), tetrahedra are straight.

At an integration point the *primary gradients* ``G = (∇u, φ, ∇φ)`` are ``B`` times the
degrees of freedom of the element (:meth:`GeneralizedSpace.operators`): the rows ``u_i,j``
(``d i + j``), then ``φ_g``, then ``φ_g,j`` (``d g + j``), ``d`` the dimension. Elements are
integrated by the degree-two rules (three points on triangles, four in tetrahedra), exact
for the energies of straight elements.
"""

from __future__ import annotations

import numpy as np

from morphogen.homogenization.fe import GAUSS as TET_GAUSS
from morphogen.mesh.tetra import TetMesh, corner_gradients
from morphogen.mesh.triangles import TRI6_EDGES, TriMesh, curved_maps, edge_deviations
from morphogen.micromorphic.space import MixedSpace

#: Integration points (barycentric coordinates) and weights (fractions of the area) of the
#: triangles: the degree-two rule
TRI_POINTS = np.array([[4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]) / 6.0
TRI_WEIGHTS = np.full(3, 1.0 / 3.0)
#: The numbers in memory at once for the operators of a chunk of elements (the elements of
#: a chunk: this over the size of the operator of an element)
CHUNK_SIZE = 4_000_000
#: Elements whose operators and matrices are computed together, at most
CHUNK = 4096


def _quadratic_gradients(dl: np.ndarray, lam: np.ndarray, edges) -> np.ndarray:
    """The gradients (m, n, d) of the quadratic shape functions (corners, then the middles
    of ``edges``) at the barycentric point ``lam`` of elements of corner gradients ``dl``
    (m, corners, d)."""
    g = [(4.0 * lam[k] - 1.0) * dl[:, k] for k in range(dl.shape[1])]
    for a, b in edges:
        g.append(4.0 * (lam[a] * dl[:, b] + lam[b] * dl[:, a]))
    return np.stack(g, axis=1)


class GeneralizedSpace(MixedSpace):
    """The degrees of freedom of a mesh (made quadratic if it is linear): ``d`` displacements
    per node, ``n_g`` generalized ones per corner node (see the module)."""

    def __init__(self, mesh, n_g: int):
        if isinstance(mesh, TriMesh):
            self.dimension, self.n_corners, self.edges = 2, 3, TRI6_EDGES
            mesh = mesh.quadratic() if mesh.order == 1 else mesh
        elif isinstance(mesh, TetMesh):
            mesh = mesh.quadratic().straight()
        else:
            raise TypeError("a TriMesh (plane strain) or a TetMesh")
        self._number(mesh, n_g)

    # -- numbering and assembly (the rest is that of MixedSpace) -------------------------

    @property
    def chunk(self) -> int:
        """The elements of a chunk (their operators within :data:`CHUNK_SIZE` numbers)."""
        size = len(self.points[1]) * self.n_primary * max(self.n_local, 1)
        return int(max(16, min(CHUNK, CHUNK_SIZE // size)))

    @property
    def n_primary(self) -> int:
        d = self.dimension
        return d * d + (1 + d) * self.n_g

    @property
    def corners(self) -> np.ndarray:
        return np.flatnonzero(self.corner)

    def element_dofs(self) -> np.ndarray:
        """The degrees of freedom of the local unknowns of every element (m, n_local)."""
        return self.offset[self.elements[:, self.lnode]] + self.comp[None, :]

    def vector(self, displacement=None, generalized=None) -> np.ndarray:
        """The vector of degrees of freedom of nodal values: ``displacement`` (nodes x d),
        ``generalized`` (nodes x n_g, read at the corners)."""
        out = np.zeros(self.n_dofs)
        d = self.dimension
        if displacement is not None:
            out[self.offset[:-1, None] + np.arange(d)] = np.asarray(displacement, dtype=float)
        if generalized is not None and self.n_g:
            c = self.corners
            out[self.offset[c][:, None] + d + np.arange(self.n_g)] = np.asarray(
                generalized, dtype=float
            )[c]
        return out

    # -- operators -----------------------------------------------------------------------

    @property
    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """The integration points (barycentric coordinates) and their weights (fractions of
        the size of the element)."""
        if self.dimension == 2:
            return TRI_POINTS, TRI_WEIGHTS
        return TET_GAUSS[2]

    def shape(self, part=None, points=None):
        """At the integration points of the elements ``part`` (or at the barycentric
        ``points``, their weights then meaningless): the gradients of the quadratic
        functions (m, q, n_nodes_el, d), the values (q, corners) and gradients (m, q,
        corners, d) of the linear functions of the corners, and the weights (m, q: the share
        of the size of the element, curved elements included)."""
        part = slice(None) if part is None else part
        el = self.elements[part]
        nodes = self.mesh.nodes
        pts, wts = self.points
        if points is not None:
            pts = np.atleast_2d(np.asarray(points, dtype=float))
            wts = np.full(len(pts), 1.0 / len(pts))
        if self.dimension == 2:
            p = nodes[el[:, :3]]
            j = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)
            det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
            rows = [np.stack([j[:, 1, 1], -j[:, 0, 1]], axis=1),
                    np.stack([-j[:, 1, 0], j[:, 0, 0]], axis=1)]  # fmt: skip
            inv = np.stack(rows, axis=1) / det[:, None, None]
            dl = np.stack([-inv[:, 0] - inv[:, 1], inv[:, 0], inv[:, 1]], axis=1)
            size = 0.5 * det
        else:
            dl = corner_gradients(nodes, el)
            a, b, c, d0 = (nodes[el[:, k]] for k in range(4))
            size = np.einsum("mi,mi->m", np.cross(b - a, c - a), d0 - a) / 6.0
        q = len(pts)
        grads = np.stack([_quadratic_gradients(dl, lam, self.edges) for lam in pts], axis=1)
        lin = np.repeat(dl[:, None], q, axis=1).copy()
        weights = size[:, None] * wts[None, :]
        if self.dimension == 2 and self.mesh.order == 2:
            dev = edge_deviations(nodes, el)
            bent = np.flatnonzero(np.abs(dev).max(axis=(1, 2)) > 0.0)
            for k, lam in enumerate(pts if len(bent) else ()):
                f = curved_maps(dl[bent], dev[bent], lam)
                detf = f[:, 0, 0] * f[:, 1, 1] - f[:, 0, 1] * f[:, 1, 0]
                finv = np.empty_like(f)
                finv[:, 0, 0], finv[:, 0, 1] = f[:, 1, 1], -f[:, 0, 1]
                finv[:, 1, 0], finv[:, 1, 1] = -f[:, 1, 0], f[:, 0, 0]
                finv /= detf[:, None, None]
                grads[bent, k] = np.einsum("bnj,bji->bni", grads[bent, k], finv)
                lin[bent, k] = np.einsum("bnj,bji->bni", lin[bent, k], finv)
                weights[bent, k] *= detf
        return grads, np.asarray(pts), lin, weights

    def operators(self, part=None, points=None) -> tuple[np.ndarray, np.ndarray]:
        """``B`` (m, q, n_primary, n_local) of the elements ``part`` (a slice or indices) at
        their integration points (or at the barycentric ``points``) and the weights of the
        integration points (m, q)."""
        grads, vals, lin, weights = self.shape(part, points)
        m, q, nn, d = grads.shape
        g = self.n_g
        b = np.zeros((m, q, self.n_primary, self.n_local))
        for i in range(d):
            for j in range(d):
                b[:, :, d * i + j, i : nn * d : d] = grads[..., j]
        nu = nn * d
        for k in range(g):
            cols = slice(nu + k, nu + self.n_corners * g, g)
            b[:, :, d * d + k, cols] = vals[None, :, :]
            for j in range(d):
                b[:, :, d * d + g + d * k + j, cols] = lin[..., j]
        return b, weights

    def point_positions(self, part: slice | None = None) -> np.ndarray:
        """The positions (m, q, d) of the integration points (those of the straight
        elements of the corners; curved triangles move them slightly)."""
        part = slice(None) if part is None else part
        pts, _ = self.points
        corners = self.mesh.nodes[self.elements[part, : self.n_corners]]
        return np.einsum("qc,mcd->mqd", pts, corners)

    # -- boundaries ----------------------------------------------------------------------

    def boundary_edges(self) -> np.ndarray:
        """The edges of the boundary of a mesh of triangles: (k, 3) the two corners
        (counterclockwise about their element) and the middle node."""
        if self.dimension != 2:
            raise ValueError("edges of the boundary: meshes of triangles")
        el = self.elements
        rows = []
        for k, (a, b) in enumerate(TRI6_EDGES):
            rows.append(np.column_stack([el[:, a], el[:, b], el[:, 3 + k]]))
        allp = np.concatenate(rows)
        key = np.sort(allp[:, :2], axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return allp[counts[inverse.ravel()] == 1]

    def edge_load(self, edges: np.ndarray, load, points: int = 3) -> np.ndarray:
        """The consistent nodal loads of a load per unit length on edges (k, 3) of the
        boundary (:meth:`boundary_edges`): ``load(x, n)`` of the points (p, 2) and outward
        normals (p, 2) of the edges, returning (p, d + n_g) values: the traction, then the
        generalized tractions (couples, double forces...) conjugate to the generalized
        degrees of freedom. Gauss-Legendre points along each (possibly curved) edge."""
        d, g = self.dimension, self.n_g
        if d != 2:
            raise ValueError("edge loads: meshes of triangles")
        s, w = np.polynomial.legendre.leggauss(points)
        s, w = 0.5 * (s + 1.0), 0.5 * w
        x = self.mesh.nodes
        x0, x1, xm = x[edges[:, 0]], x[edges[:, 1]], x[edges[:, 2]]
        out = np.zeros(self.n_dofs)
        for sk, wk in zip(s, w, strict=True):
            n0, n1, nm = (1 - sk) * (1 - 2 * sk), sk * (2 * sk - 1), 4 * sk * (1 - sk)
            pos = n0 * x0 + n1 * x1 + nm * xm
            tangent = (4 * sk - 3) * x0 + (4 * sk - 1) * x1 + (4 - 8 * sk) * xm
            length = np.linalg.norm(tangent, axis=1)
            normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / length[:, None]
            value = np.asarray(load(pos, normal), dtype=float).reshape(len(edges), d + g)
            scale = (wk * length)[:, None]
            for node, n_shape in ((edges[:, 0], n0), (edges[:, 1], n1), (edges[:, 2], nm)):
                np.add.at(out, self.offset[node][:, None] + np.arange(d),
                          n_shape * scale * value[:, :d])  # fmt: skip
            for node, n_lin in ((edges[:, 0], 1 - sk), (edges[:, 1], sk)):
                if g:
                    np.add.at(out, self.offset[node][:, None] + d + np.arange(g),
                              n_lin * scale * value[:, d:])  # fmt: skip
        return out


__all__ = ["CHUNK", "TRI_POINTS", "TRI_WEIGHTS", "GeneralizedSpace"]
