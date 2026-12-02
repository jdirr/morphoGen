"""Beams of deformable sections: the first-order kinematics of Durville (1998, 2012, 2021).

A beam is a fibre of a circular section of radius ``ρ`` whose particles, of material
coordinates ``(ξ1, ξ2)`` in the section and ``s`` along the fibre (``ξ1² + ξ2² <= ρ²``),
are placed by three vectors of the abscissa: the centre of the section ``r(s)`` and two
directors ``g1(s)``, ``g2(s)``, neither unit nor orthogonal,

    x(ξ1, ξ2, s) = r(s) + ξα gα(s),

the sections staying plane but free to stretch and shear in their plane (nine degrees of
freedom per node, no rotation). Its initial configuration ``X = R + ξα Gα`` (a helix, a
straight line...) is free of stress. At a particle, the covariant vectors of the current
and the initial configurations are ``a = (g1, g2, r' + ξα gα')`` and ``A = (G1, G2, R' + ξα
Gα')``; with ``Φ = [A1 A2 A3]``, the deformation gradient is ``F = [a1 a2 a3] Φ⁻¹`` and the
Green-Lagrange strain ``E = (Fᵀ F - I) / 2``, taken in the orthonormal frame ``Q`` of the
initial section (the axis 3 along the fibre): ``Ê = (Mᵀ c M - I) / 2``, ``M = Φ⁻¹ Q``, ``c``
the Gram matrix ``a_i · a_j``. No expansion of ``Φ⁻¹`` is needed: it is inverted at each
particle of the quadrature.

*The law.* Saint-Venant-Kirchhoff, with the remedy of Durville for Poisson locking: the
section deforms uniformly, so that the transverse strains cannot follow the axial strains
that vary across it in bending; the full law (Lamé's ``λ``, ``μ``) acts on the strain of
the centre of the section ``Ê0 = Ê(0)``, and the parts of the strain that vary across it,
``Ê - Ê0``, see no Poisson coupling: ``E`` on their normal components, ``μ`` on their shears
(Durville takes ``E`` for both; the shear modulus keeps the torsion of a circular wire at
``G J``). The energy of a section is

    w = (1 / 2) Ê0 : C0 : Ê0 ∫ dA + ∫ (1 / 2) (Ê - Ê0) : Cos : (Ê - Ê0) dA,

so that a straight wire has the stiffnesses ``E A`` in tension (its section contracting by
``ν``), ``E I`` in bending, ``G J`` in torsion, and ``G A`` in transverse shear.

*The elements.* Three nodes, quadratic along the fibre (Durville), two points of Gauss
(reduced, against shear and membrane locking), and over the disc of the section a product
quadrature (Gauss-Legendre in the radius, uniform in the angle) exact for the polynomials
of the strains. The forces and the tangent come from the gradient of the strain with
respect to the nodal vectors: with ``f_q = F e_q`` (the columns of ``F Q``) and ``b_J = Mᵀ
C_J`` (the coefficients ``C_iJ`` of the nodal vector ``J`` in the covariant vector ``a_i``),
``∂Ê_pq / ∂q_J = (b_Jp f_q + b_Jq f_p) / 2``; the geometric tangent is ``(b_J · Ŝ b_K) I``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: The quadrature along an element: two points of Gauss on [-1, 1]
GAUSS = (np.array([-1.0, 1.0]) / np.sqrt(3.0), np.array([1.0, 1.0]))
#: The quadrature of the disc: points in the radius (Gauss-Legendre) and in the angle
RADIAL, ANGULAR = 3, 8
#: Voigt order of the strains and stresses, engineering shears
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def shape_functions(xi):
    """The quadratic functions of the three nodes (ends 0 and 2, middle 1) and their
    derivatives on [-1, 1]."""
    xi = np.asarray(xi, dtype=float)
    n = np.stack([0.5 * xi * (xi - 1.0), 1.0 - xi * xi, 0.5 * xi * (xi + 1.0)], axis=-1)
    dn = np.stack([xi - 0.5, -2.0 * xi, xi + 0.5], axis=-1)
    return n, dn


def disc_quadrature(radius: float, radial: int = RADIAL, angular: int = ANGULAR):
    """Points ``(ξ1, ξ2)`` and weights of the disc of ``radius``, the centre first with a
    zero weight (the point of the strain ``Ê0``)."""
    x, w = np.polynomial.legendre.leggauss(radial)
    r = 0.5 * radius * (x + 1.0)
    wr = 0.5 * radius * w * r  # the weight r dr
    t = 2.0 * np.pi * np.arange(angular) / angular
    pts = [(0.0, 0.0)]
    wts = [0.0]
    for ri, wi in zip(r, wr, strict=True):
        for ti in t:
            pts.append((ri * np.cos(ti), ri * np.sin(ti)))
            wts.append(wi * 2.0 * np.pi / angular)
    return np.array(pts), np.array(wts)


@dataclass
class Material:
    """An isotropic elastic material of the wires: Young's modulus and Poisson's ratio."""

    young: float
    poisson: float = 0.3

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young, self.poisson
        return e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))

    def c0(self) -> np.ndarray:
        """The full law (Voigt, engineering shears) of the centres of the sections."""
        lam, mu = self.lame
        c = np.zeros((6, 6))
        c[:3, :3] = lam
        c[np.arange(3), np.arange(3)] += 2.0 * mu
        c[np.arange(3, 6), np.arange(3, 6)] = mu
        return c

    def cos(self) -> np.ndarray:
        """The law of the parts of the strains that vary across the section: no Poisson
        coupling, ``E`` on the normal strains and ``μ`` on the shears."""
        _, mu = self.lame
        return np.diag([self.young, self.young, self.young, mu, mu, mu])


@dataclass
class Fibre:
    """A beam along a polyline of ``2 m + 1`` nodes (``m`` elements of three nodes: the
    ends of an element are the nodes ``2 e`` and ``2 e + 2``, its middle ``2 e + 1``), its
    initial centres ``R`` and directors ``G1``, ``G2`` (unit vectors normal to the fibre,
    scaled by nothing: the material coordinates are lengths), the radius of its section,
    its material and, for a closed fibre, nothing else: its ends are nodes of their own."""

    nodes: np.ndarray
    g1: np.ndarray
    g2: np.ndarray
    radius: float
    material: Material
    name: str = ""
    _cache: dict = field(default_factory=dict, repr=False, init=False, compare=False)

    def __post_init__(self) -> None:
        self.nodes = np.ascontiguousarray(self.nodes, dtype=float).reshape(-1, 3)
        self.g1 = np.ascontiguousarray(self.g1, dtype=float).reshape(-1, 3)
        self.g2 = np.ascontiguousarray(self.g2, dtype=float).reshape(-1, 3)
        n = len(self.nodes)
        if n < 3 or n % 2 == 0:
            raise ValueError("a fibre: an odd number of nodes, at least 3 (2 m + 1)")
        if len(self.g1) != n or len(self.g2) != n:
            raise ValueError("a fibre: two directors at each node")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return (len(self.nodes) - 1) // 2

    @property
    def area(self) -> float:
        return float(np.pi * self.radius**2)

    def initial(self) -> np.ndarray:
        """The initial nodal vectors (nodes x 3 fields (r, g1, g2) x 3)."""
        return np.stack([self.nodes, self.g1, self.g2], axis=1)

    def element_lengths(self) -> np.ndarray:
        """The initial lengths of the elements (arc length of their quadratic centrelines)."""
        x, w = np.polynomial.legendre.leggauss(4)
        _, dn = shape_functions(x)
        out = np.zeros(self.n_elements)
        for e in range(self.n_elements):
            xe = self.nodes[2 * e : 2 * e + 3]
            d = np.einsum("gn,nk->gk", dn, xe)
            out[e] = float(np.sum(w * np.linalg.norm(d, axis=1)))
        return out

    def reference(self) -> dict:
        """The quantities of the initial configuration at the points of the quadrature,
        computed once: the length scale ``J = ds / dξ`` of each element (half its length),
        the derivatives of the shape functions in ``s``, the coefficients ``C`` of the
        nodal vectors in the covariant vectors, ``M = Φ⁻¹ Q`` and the volume weights."""
        if "ref" in self._cache:
            return self._cache["ref"]
        xg, wg = GAUSS
        n, dn = shape_functions(xg)  # (g, 3)
        pts, wts = disc_quadrature(self.radius)
        m, ng, nc = self.n_elements, len(xg), len(pts)
        half = 0.5 * self.element_lengths()  # J = ds / dξ, the abscissa s the arc length
        ds = dn[None, :, :] / half[:, None, None]  # (e, g, 3)
        q0 = self.initial()
        index = 2 * np.arange(m)[:, None] + np.arange(3)[None, :]  # (e, 3) nodes
        qe = q0[index]  # (e, 3 nodes, 3 fields, 3)
        g1 = np.einsum("gn,enk->egk", n, qe[:, :, 1])
        g2 = np.einsum("gn,enk->egk", n, qe[:, :, 2])
        dr = np.einsum("egn,enk->egk", ds, qe[:, :, 0])
        dg1 = np.einsum("egn,enk->egk", ds, qe[:, :, 1])
        dg2 = np.einsum("egn,enk->egk", ds, qe[:, :, 2])
        # the covariant vectors A at each point (e, g, c): A1, A2 and A3 = R' + ξα Gα'
        a3 = (dr[:, :, None, :] + pts[None, None, :, 0, None] * dg1[:, :, None, :]
              + pts[None, None, :, 1, None] * dg2[:, :, None, :])  # fmt: skip
        phi = np.empty((m, ng, nc, 3, 3))
        phi[..., :, 0] = g1[:, :, None, :]
        phi[..., :, 1] = g2[:, :, None, :]
        phi[..., :, 2] = a3
        inv = np.linalg.inv(phi)
        det = np.linalg.det(phi)
        # the orthonormal frame of the section at its centre: e3 along A3(0), e1 from G1
        e3 = a3[:, :, 0] / np.linalg.norm(a3[:, :, 0], axis=-1, keepdims=True)
        e1 = g1 - np.einsum("egk,egk->eg", g1, e3)[..., None] * e3
        e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
        e2 = np.cross(e3, e1)
        q = np.stack([e1, e2, e3], axis=-1)  # (e, g, 3, 3): columns e1 e2 e3
        mm = np.einsum("egcij,egjk->egcik", inv, q)  # M = Φ⁻¹ Q at each point
        # the coefficients C[i, node, field] of the nodal vectors in a_i at each point
        coef = np.zeros((m, ng, nc, 3, 3, 3))
        coef[:, :, :, 0, :, 1] = n[None, :, None, :]
        coef[:, :, :, 1, :, 2] = n[None, :, None, :]
        coef[:, :, :, 2, :, 0] = ds[:, :, None, :]
        coef[:, :, :, 2, :, 1] = ds[:, :, None, :] * pts[None, None, :, 0, None]
        coef[:, :, :, 2, :, 2] = ds[:, :, None, :] * pts[None, None, :, 1, None]
        coef = coef.reshape(m, ng, nc, 3, 9)
        weight = (wg[None, :, None] * half[:, None, None]) * wts[None, None, :] * np.abs(det)
        centre = wg[None, :] * half[:, None] * np.sum(wts[None, None, :] * np.abs(det), axis=2)
        ref = {"index": index, "coef": coef, "M": mm, "weight": weight, "centre": centre,
               "points": pts}  # fmt: skip
        self._cache["ref"] = ref
        return ref


def _strain_parts(coef, mm, qe):
    """At each point: ``f = a M`` (the columns ``F e_q``), ``b_J = Mᵀ C_J``, the strain
    ``Ê`` (3 x 3) and its gradient in Voigt rows (6 x 27)."""
    a = np.matmul(coef, qe)  # (…, 3 vectors a_i, 3)
    f = np.matmul(np.swapaxes(mm, -1, -2), a)  # (…, q, k): f_q
    b = np.matmul(np.swapaxes(coef, -1, -2), mm)  # (…, J, p)
    strain = 0.5 * (np.matmul(f, np.swapaxes(f, -1, -2)) - np.eye(3))
    grad = np.empty((*f.shape[:-2], 6, 9, 3))
    for row, (p, q) in enumerate(_VOIGT):
        g = b[..., :, p, None] * f[..., None, q, :]
        if p == q:
            grad[..., row, :, :] = g
        else:
            grad[..., row, :, :] = g + b[..., :, q, None] * f[..., None, p, :]
    voigt = np.stack([strain[..., p, q] * (1.0 if p == q else 2.0) for p, q in _VOIGT], axis=-1)
    return b, strain, voigt, grad.reshape(*grad.shape[:-2], 27)


def _tensor(s):
    """Voigt stresses as symmetric 3 x 3 tensors."""
    t = np.empty((*s.shape[:-1], 3, 3))
    for row, (p, q) in enumerate(_VOIGT):
        t[..., p, q] = s[..., row]
        t[..., q, p] = s[..., row]
    return t


def fibre_forces(fibre: Fibre, q: np.ndarray, tangent: bool = True):
    """The internal energy of a fibre at the nodal vectors ``q`` (nodes x 3 fields x 3),
    its internal forces (same shape) and, if asked, the tangent of each element (27 x 27,
    the order: node, field, component) with the nodes of each element."""
    ref = fibre.reference()
    index, coef, mm = ref["index"], ref["coef"], ref["M"]
    m = len(index)
    qe = q[index].reshape(m, 9, 3)[:, None, None, :, :]
    b, _, voigt, grad = _strain_parts(coef, mm, qe)  # points (e, g, c)
    c0 = fibre.material.c0()
    cos = fibre.material.cos()
    # the centre of each section (c = 0) and the variations across it
    e0 = voigt[:, :, 0]  # (e, g, 6)
    g0 = grad[:, :, 0]  # (e, g, 6, 27)
    de = voigt[:, :, 1:] - e0[:, :, None]  # (e, g, c, 6)
    dg = grad[:, :, 1:] - g0[:, :, None]  # (e, g, c, 6, 27)
    w = ref["weight"][:, :, 1:]  # (e, g, c)
    wc = ref["centre"]  # (e, g)
    s0 = e0 @ c0  # C symmetric
    s1 = de @ cos
    energy = 0.5 * float(np.sum(wc[..., None] * s0 * e0) + np.sum(w[..., None] * s1 * de))
    ws0 = (wc[..., None] * s0).reshape(m, 1, -1)  # (e, 1, g*6)
    ws1 = (w[..., None] * s1).reshape(m, 1, -1)  # (e, 1, g*c*6)
    fe = (ws0 @ g0.reshape(m, -1, 27))[:, 0] + (ws1 @ dg.reshape(m, -1, 27))[:, 0]
    forces = np.zeros((fibre.n_nodes, 3, 3))
    np.add.at(forces, index, fe.reshape(m, 3, 3, 3))
    if not tangent:
        return energy, forces, None
    a0 = (g0 * wc[..., None, None]).reshape(m, -1, 27)
    k = np.swapaxes(a0, 1, 2) @ (c0 @ g0).reshape(m, -1, 27)
    a1 = (dg * w[..., None, None]).reshape(m, -1, 27)
    k += np.swapaxes(a1, 1, 2) @ (cos @ dg).reshape(m, -1, 27)
    # the geometric parts: (b_J · Ŝ b_K) I, of the centre and of each point
    t0 = _tensor(s0)  # (e, g, 3, 3)
    t1 = _tensor(s1)  # (e, g, c, 3, 3)
    b0 = b[:, :, 0]  # (e, g, 9, 3)
    bc = b[:, :, 1:]  # (e, g, c, 9, 3)
    geo = np.sum(wc[..., None, None] * (b0 @ t0 @ np.swapaxes(b0, -1, -2)), axis=1)
    geo += np.sum(w[..., None, None] * (bc @ t1 @ np.swapaxes(bc, -1, -2)), axis=(1, 2))
    # Ŝ1 acts on Ê(ξ) - Ê(0): its geometric part at the centre with the opposite sign
    t1sum = np.sum(w[..., None, None] * t1, axis=2)  # (e, g, 3, 3)
    geo -= np.sum(b0 @ t1sum @ np.swapaxes(b0, -1, -2), axis=1)
    big = k.reshape(m, 9, 3, 9, 3) + geo[:, :, None, :, None] * np.eye(3)[None, None, :, None, :]
    return energy, forces, (big.reshape(m, 27, 27), index)
