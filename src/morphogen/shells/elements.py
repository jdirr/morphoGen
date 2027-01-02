"""Flat shell elements of four nodes for walls that fold: tubes, boxes, the cells of a
honeycomb, the skins of a lattice (theory notes, §461).

:class:`FlatShells` holds quadrilaterals in space, each flat, of a stiffness ``[[A, B], [Bᵀ,
D]]`` and a transverse shear ``F`` of its own, in the axes of its wall (a laminate,
:class:`morphogen.laminates.clt.Laminate`, or any homogenized plate). Each node carries six
degrees of freedom in the global axes, its translations and its rotations (right-handed), so
that walls meet at any angle. In the axes of the element (``e3`` its normal):

* **membrane**: the bilinear quadrilateral with the two incompatible modes of Wilson, corrected
  by Taylor, Beresford and Wilson (1976) to pass the patch test on any shape: a wall bends in
  its plane without locking;
* **bending and transverse shear**: Reissner and Mindlin's plate, its shear strains sampled at
  the middles of the sides (MITC4: Bathe and Dvorkin 1985), free of locking as the wall
  thins;
* **the rotation about the normal** follows the rotation ``½ (v,x - u,y)`` of the plane (Hughes
  and Brezzi 1989), by a weak stiffness, :data:`DRILLING` of ``A66``;
* **geometric stiffness** ``∫ ∇u·N ∇u`` of the three translations under the membrane forces
  ``N`` (:meth:`FlatShells.geometric`).

The coupling ``B`` enters the strains of the incompatible modes, condensed in each element.
The results are the resultants at the points of integration (:meth:`FlatShells.resultants`).

Past buckling (:meth:`FlatShells.large`), the membrane strains are those of Green and Lagrange,
``½ (u_α,β + u_β,α + Σ_k u_k,α u_k,β)`` over the three translations, from a stress-free initial
deflection if any, the curvatures those of small rotations: the strains of von Kármán's plates
in walls that may also turn together.

References: R. L. Taylor, P. J. Beresford, E. L. Wilson, Int. J. Numer. Methods Eng. 10
(1976) 1211; K.-J. Bathe, E. N. Dvorkin, Int. J. Numer. Methods Eng. 21 (1985) 367; T. J. R.
Hughes, F. Brezzi, Comput. Methods Appl. Mech. Eng. 72 (1989) 105."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FlatShells", "LargeState", "PlateSection", "glued", "plate_section"]

#: The stiffness that ties the rotation about the normal of a wall to that of its plane, over
#: its in-plane shear stiffness ``A66``: weak, so that the walls do not stiffen in their plane
DRILLING = 1e-3
#: The largest distance of a node of an element from its mean plane, over its size
WARPING = 1e-6

#: The parametric coordinates of the nodes, and of the points of integration
_CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_GAUSS = _CORNERS / np.sqrt(3.0)


@dataclass(frozen=True)
class PlateSection:
    """What a wall is made of: its stiffness ``abd`` (6 x 6, ``[[A, B], [Bᵀ, D]]`` about its
    middle, in the axes of the wall), its transverse ``shear`` stiffness (2 x 2), its
    ``thickness``, its ``mass`` per unit area and the ``laminate`` that it came from, if any."""

    abd: np.ndarray
    shear: np.ndarray
    thickness: float
    mass: float = 0.0
    laminate: object = None

    def __post_init__(self) -> None:
        abd, shear = np.asarray(self.abd, dtype=float), np.asarray(self.shear, dtype=float)
        if abd.shape != (6, 6) or shear.shape != (2, 2):
            raise ValueError("a section: a stiffness of 6 x 6 and a transverse shear of 2 x 2")
        for name, k in (("stiffness", abd), ("transverse shear", shear)):
            if not (np.allclose(k, k.T, rtol=0.0, atol=1e-8 * np.abs(k).max())
                    and np.linalg.eigvalsh(k).min() > 0):  # fmt: skip
                raise ValueError(f"a section: a symmetric positive {name}")
        if not self.thickness > 0:
            raise ValueError("a section: a positive thickness")
        object.__setattr__(self, "abd", abd)
        object.__setattr__(self, "shear", shear)

    @classmethod
    def homogeneous(cls, young: float, poisson: float, thickness: float,
                    density: float = 0.0) -> PlateSection:  # fmt: skip
        """A plate of one isotropic solid."""
        q = young / (1.0 - poisson**2) * np.array([[1.0, poisson, 0.0], [poisson, 1.0, 0.0],
                                                   [0.0, 0.0, 0.5 * (1.0 - poisson)]])  # fmt: skip
        abd = np.zeros((6, 6))
        abd[:3, :3], abd[3:, 3:] = q * thickness, q * thickness**3 / 12.0
        shear = 5.0 / 6.0 * thickness * 0.5 * young / (1.0 + poisson) * np.eye(2)
        return cls(abd, shear, float(thickness), float(density) * float(thickness))


def glued(lower, upper) -> PlateSection:
    """Two plates (:func:`plate_section`) glued on each other, ``lower`` below ``upper``, both
    following one normal: the double walls of a honeycomb."""
    parts = [plate_section(lower), plate_section(upper)]
    total = parts[0].thickness + parts[1].thickness
    abd, z = np.zeros((6, 6)), -0.5 * total
    for part in parts:
        z += 0.5 * part.thickness
        a, b, d = part.abd[:3, :3], part.abd[:3, 3:], part.abd[3:, 3:]
        abd[:3, :3] += a
        abd[:3, 3:] += b + z * a
        abd[3:, 3:] += d + z * (b + b.T) + z * z * a
        z += 0.5 * part.thickness
    abd[3:, :3] = abd[:3, 3:].T
    own = [p.laminate for p in parts]
    laminate = None if None in own else type(own[0])([*own[0].layers, *own[1].layers])
    return PlateSection(abd, parts[0].shear + parts[1].shear, total,
                        parts[0].mass + parts[1].mass, laminate)  # fmt: skip


def plate_section(value) -> PlateSection:
    """A :class:`PlateSection` from one, from a laminate (its ``stiffness()``) or from the
    mapping of :func:`~morphogen.homogenization.plates.plate_stiffness` (with its transverse
    shear)."""
    if isinstance(value, PlateSection):
        return value
    entries = value.stiffness() if hasattr(value, "stiffness") else value
    if not isinstance(entries, dict) or "tensor" not in entries:
        raise ValueError(
            "a section: a laminate, a PlateSection or the mapping of plate_stiffness (its "
            "tensor, its shear_stiffness and its thickness)"
        )
    if entries.get("shear_stiffness") is None:
        raise ValueError("a section: its transverse shear (plate_stiffness(..., shear=True))")
    return PlateSection(
        entries["tensor"],
        entries["shear_stiffness"],
        float(entries["thickness"]),
        float(entries.get("mass") or 0.0),
        value if hasattr(value, "first_ply_failure") else None,
    )


@dataclass(frozen=True)
class LargeState:
    """What :meth:`FlatShells.large` gives: the ``strains`` (the membrane strains and the
    curvatures, m x 4 x 6) and the ``resultants`` at the points of integration, in the axes of the
    elements; the ``energy`` of each element, the ``forces`` of its nodes (m x 24, global axes)
    and its ``tangent`` stiffness (m x 24 x 24; None where it was not asked for)."""

    strains: np.ndarray
    resultants: np.ndarray
    energy: np.ndarray
    forces: np.ndarray
    tangent: np.ndarray | None


def _products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``Σ_k a_k,α b_k,β``, symmetric, in the order 11, 22, 12 (the last one twice)."""
    both = np.einsum("mpki,mpkj->mpij", a, b)
    return np.stack([both[..., 0, 0], both[..., 1, 1], both[..., 0, 1] + both[..., 1, 0]], axis=-1)


def _shape(xi, eta) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bilinear functions of the four nodes and their derivatives by ``ξ`` and ``η``."""
    xi, eta = np.asarray(xi, dtype=float)[..., None], np.asarray(eta, dtype=float)[..., None]
    a, b = _CORNERS[:, 0], _CORNERS[:, 1]
    return (0.25 * (1 + a * xi) * (1 + b * eta), 0.25 * a * (1 + b * eta),
            0.25 * b * (1 + a * xi))  # fmt: skip


class FlatShells:
    """The flat quadrilateral shell elements ``quads`` (m x 4, the indices of their nodes,
    turning about their normals) on the ``nodes`` (n x 3), of the stiffness ``abd`` and the
    transverse ``shear`` (one for all or one per element) in the axes of their walls: the
    first along ``direction`` (a vector, or one per element) laid in the plane of the element,
    the normal the third (see the module)."""

    def __init__(self, nodes, quads, abd, shear, direction) -> None:
        self.nodes = np.asarray(nodes, dtype=float).reshape(-1, 3)
        self.quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
        m = len(self.quads)
        self.abd = np.broadcast_to(np.asarray(abd, dtype=float), (m, 6, 6))
        self.shear = np.broadcast_to(np.asarray(shear, dtype=float), (m, 2, 2))
        x = self.nodes[self.quads]
        normal = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
        size = np.linalg.norm(normal, axis=1)
        if np.any(~(size > 0)):
            raise ValueError("shell elements: one without an area")
        e3 = normal / size[:, None]
        d = np.broadcast_to(np.asarray(direction, dtype=float), (m, 3))
        e1 = d - np.einsum("mi,mi->m", d, e3)[:, None] * e3
        length = np.linalg.norm(e1, axis=1)
        if np.any(length < 1e-8 * np.linalg.norm(d, axis=1)):
            raise ValueError("shell elements: a direction along the normal of one of them")
        e1 /= length[:, None]
        #: the axes of the elements (m x 3 x 3, their rows: first axis, second axis, normal)
        self.axes = np.stack([e1, np.cross(e3, e1), e3], axis=1)
        self.centres = x.mean(axis=1)
        local = np.einsum("mij,maj->mai", self.axes, x - self.centres[:, None])
        if np.any(np.abs(local[:, :, 2]).max(axis=1) > WARPING * np.sqrt(size)):
            raise ValueError("shell elements: one whose four nodes are not in a plane")
        #: the coordinates of the nodes in the plane of their element (m x 4 x 2)
        self.local = local[:, :, :2]
        self._matrices()

    def __len__(self) -> int:
        return len(self.quads)

    def _jacobian(self, dxi, deta):
        """``J = [[x,ξ y,ξ], [x,η y,η]]`` (m x 2 x 2), its determinant and its inverse."""
        j = np.stack([np.einsum("a,mai->mi", dxi, self.local),
                      np.einsum("a,mai->mi", deta, self.local)], axis=1)  # fmt: skip
        det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
        if np.any(det <= 0):
            raise ValueError("shell elements: one that is not convex")
        inv = np.stack([np.stack([j[:, 1, 1], -j[:, 0, 1]], axis=1),
                        np.stack([-j[:, 1, 0], j[:, 0, 0]], axis=1)], axis=1)  # fmt: skip
        return j, det, inv / det[:, None, None]

    def _gradients(self, xi: float, eta: float):
        """The functions of the nodes at a point, their gradients in the plane (m x 2 x 4) and
        the determinant of the Jacobian."""
        n, dxi, deta = _shape(xi, eta)
        _, det, inv = self._jacobian(dxi, deta)
        return n, np.einsum("mij,ja->mia", inv, np.stack([dxi, deta])), det

    def _edge_shear(self, xi: float, eta: float, along: int) -> np.ndarray:
        """The covariant shear strain along ``ξ`` (0) or ``η`` (1) at the middle of a side, a
        row over the 24 degrees of freedom (local axes): ``w,ξ + θy x,ξ - θx y,ξ``."""
        n, dxi, deta = _shape(xi, eta)
        d = (dxi, deta)[along]
        j = np.einsum("a,mai->mi", d, self.local)
        row = np.zeros((len(self.quads), 24))
        row[:, 2::6] = d
        row[:, 3::6] = -n * j[:, 1:]
        row[:, 4::6] = n * j[:, :1]
        return row

    def _matrices(self) -> None:
        m = len(self.quads)
        # the strains of the incompatible modes: the Jacobian at the centre, scaled (Taylor)
        _, dxi, deta = _shape(0.0, 0.0)
        _, det0, inv0 = self._jacobian(dxi, deta)
        sides = [self._edge_shear(0.0, -1.0, 0), self._edge_shear(0.0, 1.0, 0),
                 self._edge_shear(-1.0, 0.0, 1), self._edge_shear(1.0, 0.0, 1)]  # fmt: skip
        k = np.zeros((m, 24, 24))
        kau = np.zeros((m, 4, 24))
        kaa = np.zeros((m, 4, 4))
        self._b = np.zeros((m, 4, 6, 24))  # the strains and curvatures at the Gauss points
        self._g = np.zeros((m, 4, 6, 4))  # those of the incompatible modes
        self._s = np.zeros((m, 4, 2, 24))  # the transverse shear strains
        self._grad = np.zeros((m, 4, 2, 4))
        self.weights = np.zeros((m, 4))
        self._held = np.zeros((m, 24, 24))  # the transverse shear and the drilling rotations
        drill = DRILLING * self.abd[:, 2, 2]
        for p, (xi, eta) in enumerate(_GAUSS):
            n, g, det = self._gradients(xi, eta)
            self._grad[:, p], self.weights[:, p] = g, det
            b = np.zeros((m, 6, 24))
            b[:, 0, 0::6], b[:, 1, 1::6] = g[:, 0], g[:, 1]
            b[:, 2, 0::6], b[:, 2, 1::6] = g[:, 1], g[:, 0]
            b[:, 3, 4::6], b[:, 4, 3::6] = g[:, 0], -g[:, 1]  # κ11 = θy,x, κ22 = -θx,y
            b[:, 5, 4::6], b[:, 5, 3::6] = g[:, 1], -g[:, 0]
            modes = np.zeros((m, 2, 2))  # the gradients of 1 - ξ² and 1 - η²
            modes[:, :, 0] = -2.0 * xi * inv0[:, :, 0]
            modes[:, :, 1] = -2.0 * eta * inv0[:, :, 1]
            modes *= (det0 / det)[:, None, None]
            inc = np.zeros((m, 6, 4))
            inc[:, 0, :2], inc[:, 1, 2:] = modes[:, 0], modes[:, 1]
            inc[:, 2, :2], inc[:, 2, 2:] = modes[:, 1], modes[:, 0]
            # the assumed transverse shear, from the middles of the sides
            cov = np.stack([0.5 * (1 - eta) * sides[0] + 0.5 * (1 + eta) * sides[1],
                            0.5 * (1 - xi) * sides[2] + 0.5 * (1 + xi) * sides[3]],
                           axis=1)  # fmt: skip
            _, dx, de = _shape(xi, eta)
            _, _, inv = self._jacobian(dx, de)
            s = np.einsum("mij,mjd->mid", inv, cov)
            turn = np.zeros((m, 24))  # θz - ½ (v,x - u,y)
            turn[:, 5::6] = n
            turn[:, 0::6], turn[:, 1::6] = 0.5 * g[:, 1], -0.5 * g[:, 0]
            cb = np.einsum("mij,mjd->mid", self.abd, b) * det[:, None, None]
            ci = np.einsum("mij,mjd->mid", self.abd, inc) * det[:, None, None]
            k += np.einsum("mid,mie->mde", b, cb)
            self._held += np.einsum("mid,mij,mje,m->mde", s, self.shear, s, det, optimize=True)
            self._held += np.einsum("md,me,m->mde", turn, turn, drill * det, optimize=True)
            kau += np.einsum("mia,mid->mad", inc, cb)
            kaa += np.einsum("mia,mib->mab", inc, ci)
            self._b[:, p], self._g[:, p], self._s[:, p] = b, inc, s
        self._kaa = kaa
        self._condense = -np.linalg.solve(kaa, kau)  # the incompatible modes from the nodes
        k += self._held + np.einsum("mad,mae->mde", kau, self._condense)
        self.ke = self._rotated(0.5 * (k + k.transpose(0, 2, 1)))

    def _rotated(self, k: np.ndarray) -> np.ndarray:
        """Matrices of elements (m x 24 x 24) from their own axes to the global ones."""
        blocks = k.reshape(-1, 8, 3, 8, 3)
        return np.einsum("mki,makbl,mlj->maibj", self.axes, blocks, self.axes,
                         optimize=True).reshape(-1, 24, 24)  # fmt: skip

    def _local_values(self, u) -> np.ndarray:
        """The degrees of freedom of each element in its axes (m x 24) of ``u`` (n x 6)."""
        values = np.asarray(u, dtype=float).reshape(-1, 6)[self.quads].reshape(-1, 8, 3)
        return np.einsum("mij,maj->mai", self.axes, values).reshape(-1, 24)

    @property
    def dofs(self) -> np.ndarray:
        """The global degrees of freedom of the elements (m x 24)."""
        return (6 * self.quads[:, :, None] + np.arange(6)).reshape(-1, 24)

    @property
    def areas(self) -> np.ndarray:
        """The areas of the elements."""
        return self.weights.sum(axis=1)

    def strains(self, u) -> np.ndarray:
        """The membrane strains and the curvatures (m x 4 x 6) at the points of integration of
        the displacements ``u`` (n x 6), in the axes of the elements."""
        v = self._local_values(u)
        modes = np.einsum("mad,md->ma", self._condense, v)
        return np.einsum("mpid,md->mpi", self._b, v) + np.einsum("mpia,ma->mpi", self._g, modes)

    def resultants(self, u) -> np.ndarray:
        """The resultants ``(N11, N22, N12, M11, M22, M12)`` (m x 4 x 6) at the points of
        integration, in the axes of the elements."""
        return np.einsum("mij,mpj->mpi", self.abd, self.strains(u))

    def shear_forces(self, u) -> np.ndarray:
        """The transverse shear forces ``(Q1, Q2)`` (m x 4 x 2) at the points of integration."""
        gamma = np.einsum("mpid,md->mpi", self._s, self._local_values(u))
        return np.einsum("mij,mpj->mpi", self.shear, gamma)

    def geometric(self, membrane) -> np.ndarray:
        """The geometric stiffness (m x 24 x 24, global axes) of the membrane forces ``(N11,
        N22, N12)`` at the points of integration (m x 4 x 3, or one for each element: m x 3),
        positive in tension."""
        n = np.asarray(membrane, dtype=float)
        if n.ndim == 2:
            n = np.broadcast_to(n[:, None], (len(n), 4, 3))
        tensor = np.stack([np.stack([n[..., 0], n[..., 2]], axis=-1),
                           np.stack([n[..., 2], n[..., 1]], axis=-1)], axis=-2)  # fmt: skip
        g = self._grad
        scalar = np.einsum("mpia,mpij,mpjb,mp->mab", g, tensor, g, self.weights, optimize=True)
        out = np.zeros((len(self.quads), 24, 24))
        for c in range(3):  # the three translations alike: the same matrix in any axes
            out[:, c::6, c::6] = scalar
        return out

    def large(self, u, initial=None, *, tangent: bool = True) -> LargeState:
        """The state of the displacements ``u`` (n x 6) with the membrane strains of Green and
        Lagrange (see the module), from the stress-free ``initial`` displacements (n x 6: a
        small deflection of the walls): the strains, the energy and the forces of each element,
        and its ``tangent`` stiffness."""
        v = self._local_values(u)
        m = len(v)
        each = v.reshape(m, 4, 6)[:, :, :3]
        slope = np.einsum("mpia,mak->mpki", self._grad, each, optimize=True)  # u_k,i
        quad = _products(0.5 * slope, slope)
        if initial is not None:
            first = self._local_values(initial).reshape(m, 4, 6)[:, :, :3]
            before = np.einsum("mpia,mak->mpki", self._grad, first, optimize=True)
            quad = quad + _products(slope, before)
            slope = slope + before
        # the strains of the nodes, then those of the incompatible modes, condensed
        b = self._b.copy()
        g = self._grad
        for k in range(3):
            own = slope[:, :, k, :, None] * g
            b[:, :, 0, k::6] += own[:, :, 0]
            b[:, :, 1, k::6] += own[:, :, 1]
            b[:, :, 2, k::6] += slope[:, :, k, 0, None] * g[:, :, 1]
            b[:, :, 2, k::6] += slope[:, :, k, 1, None] * g[:, :, 0]
        strain = np.einsum("mpid,md->mpi", self._b, v, optimize=True)
        strain[:, :, :3] += quad
        w = self.weights[:, :, None, None]
        modes = self._g.reshape(m, 24, 4)
        cg = (w * (self.abd[:, None] @ self._g)).reshape(m, 24, 4)
        alpha = -np.linalg.solve(self._kaa, np.einsum("mia,mi->ma", cg, strain.reshape(m, 24))[
            :, :, None])  # fmt: skip
        strain = strain + (modes @ alpha).reshape(m, 4, 6)
        stress = np.einsum("mij,mpj->mpi", self.abd, strain)
        held = np.einsum("mde,me->md", self._held, v)
        rows = b.reshape(m, 24, 24)
        weighted = (self.weights[:, :, None] * stress).reshape(m, 24)
        force = np.einsum("mid,mi->md", rows, weighted) + held
        energy = 0.5 * np.einsum("mi,mi->m", weighted, strain.reshape(m, 24))
        energy += 0.5 * np.einsum("md,md->m", held, v)
        turned = np.einsum("mji,maj->mai", self.axes, force.reshape(m, 8, 3)).reshape(m, 24)
        stiffness = None
        if tangent:
            cb = (w * (self.abd[:, None] @ b)).reshape(m, 24, 24)
            kau = modes.transpose(0, 2, 1) @ cb
            k = rows.transpose(0, 2, 1) @ cb + self._held
            k -= kau.transpose(0, 2, 1) @ np.linalg.solve(self._kaa, kau)
            stiffness = self._rotated(0.5 * (k + k.transpose(0, 2, 1)))
            stiffness += self.geometric(stress[:, :, :3])
        return LargeState(strain, stress, energy, turned, stiffness)

    def motion(self, element, xi, eta) -> np.ndarray:
        """The translations of points of elements, rows over the 24 degrees of freedom of each
        (global axes; k x 3 x 24)."""
        element = np.asarray(element, dtype=np.int64)
        n, _, _ = _shape(np.broadcast_to(xi, element.shape), np.broadcast_to(eta, element.shape))
        out = np.zeros((len(element), 3, 24))
        for a in range(4):
            out[:, :, 6 * a : 6 * a + 3] = n[:, a, None, None] * np.eye(3)
        return out
