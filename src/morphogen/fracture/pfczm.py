"""Fracture of periodic cells of the plane by the phase-field cohesive zone model (PF-CZM,
Wu 2017; Wu & Nguyen 2018), and its exact derivatives along the loading path: the cells
designed for their fracture (Berkovich & Buehler 2026; :mod:`morphogen.optimization.fracture`).

**The cell.** A grid of ``nx x ny`` square pixels of side ``h`` on a torus (the cell of width
``nx h`` and height ``ny h`` tiles the plane), bilinear elements with four Gauss points, a
density ``rho`` per pixel. The displacement is ``e eps_hat x + u``, ``u`` periodic: the
fluctuation, the damage ``d`` (0 sound, 1 broken) and the cracks run across the sides of the
cell.

**The model.** Under the macroscopic strain ``e eps_hat``, the energy of the cell is::

    Pi(u, d) = int (omega(d) + k) E psi_1(e eps_hat + grad_s u) dA
               + int G_c / pi ((2 d - d^2) / l + l |grad d|^2) dA,

    omega(d) = (1 - d)^2 / ((1 - d)^2 + a_1 d (1 - d / 2)),   a_1 = 4 l_ch / (pi l),
    l_ch = E G_c / f_t^2,

``psi_1`` the elastic energy at unit Young's modulus (plane strain by default, or plane
stress), ``k`` a residual stiffness: the cracks open by the linear softening law of a cohesive
crack of strength ``f_t`` and toughness ``G_c``, whatever the regularization length ``l``
(the peak stress and the work do not depend on it, unlike those of the models AT1 and AT2 of
:mod:`morphogen.fracture.phasefield`). ``a_1`` is that of each pixel: the disorder of its
strength and toughness (:mod:`morphogen.fracture.disorder`) enters the degradation. The
whole stress is degraded; the damage is driven by the Rankine measure ``Y = <sigma_1>_+^2 /
(2 E)`` of the undamaged stress (its largest principal stress in the plane), through its
history ``H = max Y`` over the path, and bound to ``d_prev <= d <= 1``.

**The densities** (SIMP): ``E = E_min + (E_0 - E_min) rho^p``, ``G_c = m_G (G_min + (G_0 -
G_min) rho^p)``, ``f_t = m_f (f_min + (f_0 - f_min) rho^p)``, ``p = 3``, the floors ``E_min =
1e-9 E_0``, ``G_min = 0.05 G_0``, ``f_min = 0.02 f_0``, ``m_f`` and ``m_G`` the multipliers of
the disorder.

**The loading.** The uniaxial strain along the direction ``phi`` of the plane: ``eps_hat = n
x n`` (Voigt ``(cos^2 phi, sin^2 phi, 2 sin phi cos phi)``), its amplitude ``e`` ramped to
``strain`` in ``steps`` steps of ``sweeps`` staggered sweeps each: the history of the step
from the fluctuation of the damage before it, the damage that minimizes its energy under its
bounds (projected Newton), the fluctuation of that damage. At fixed damage the cell is linear:
the stress along the loading at the end of a step is ``r_n = e_n C(d_n)``, ``C(d) = eps_hat :
C_hom(d) : eps_hat`` the modulus of the damaged cell along ``n`` (``n . Sigma . n``, Hill's
macroscopic stress). The work ``W = int r de`` (trapezoids from the origin), the peak stress
``max r_n`` and the modulus ``C(0)`` of the sound cell are those of the cell per unit area.

**The derivatives** (:meth:`FractureCell.gradient`). The adjoint of the whole path, step by
step backwards: the elastic problem of each damage (one solve of its transposed stiffness),
the history (the branch of each maximum), the damage of each sweep (its stationarity on the
free nodes, the active set of its bounds frozen: one solve of the reduced Hessian) and the
modulus of each step (by the minimum of the elastic energy: no adjoint). They are exact for
the discrete path, the damage of each sweep solved to convergence, almost everywhere: where
a branch of a maximum or an active set changes, the path has a kink. Berkovich and Buehler
optimized with derivatives smoothed through these primitives (straight-through estimators)
and checked them against the exact adjoint; morphoGen uses the exact one.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

log = logging.getLogger("morphogen")

PLANES = ("strain", "stress")
OBJECTIVES = ("work", "peak", "modulus")
#: The softening laws of the model (Wu 2017, 2018): the exponent ``p`` and the coefficients
#: ``a_2``, ``a_3`` of the degradation ``omega(d) = (1 - d)^p / ((1 - d)^p + a_1 d (1 + a_2 d
#: + a_2 a_3 d^2))`` whose damage band opens as a cohesive crack of the law: linear, exponential
#: (``f_t exp(-f_t w / G_c)``) and that of concrete of Cornelissen, Hordijk and Reinhardt
#: (1986). Each has the strength ``f_t`` and the toughness ``G_c`` (the area under its curve).
SOFTENING = {
    "linear": (2.0, -0.5, 0.0),
    "exponential": (2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
    "cornelissen": (2.0, 1.3868, 0.6567),
}

_GAUSS = 1.0 / math.sqrt(3.0)
_POINTS = ((-_GAUSS, -_GAUSS), (_GAUSS, -_GAUSS), (_GAUSS, _GAUSS), (-_GAUSS, _GAUSS))
_CORNERS = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))


def direction_strain(direction: float) -> np.ndarray:
    """The unit uniaxial strain ``n x n`` along the direction ``direction`` (degrees from the
    x axis of the cell), in Voigt notation with the engineering shear."""
    t = math.radians(float(direction))
    c, s = math.cos(t), math.sin(t)
    return np.array([c * c, s * s, 2.0 * s * c])


def _bilinear(h: float):
    """Shape functions ``N[q, a]``, gradients ``G[q, i, a]``, strain matrices ``B[q, 3, 8]``
    of the square bilinear element of side ``h`` at its four Gauss points, and the weight of a
    point (``h^2 / 4``)."""
    n = np.empty((4, 4))
    g = np.empty((4, 2, 4))
    for q, (xi, eta) in enumerate(_POINTS):
        for a, (xa, ya) in enumerate(_CORNERS):
            n[q, a] = 0.25 * (1.0 + xa * xi) * (1.0 + ya * eta)
            g[q, 0, a] = 0.5 * xa * (1.0 + ya * eta) / h
            g[q, 1, a] = 0.5 * ya * (1.0 + xa * xi) / h
    b = np.zeros((4, 3, 8))
    b[:, 0, 0::2] = g[:, 0]
    b[:, 1, 1::2] = g[:, 1]
    b[:, 2, 0::2] = g[:, 1]
    b[:, 2, 1::2] = g[:, 0]
    return n, g, b, 0.25 * h * h


def _omega(d: np.ndarray, a1: np.ndarray, p=2.0, a2=-0.5, a3=0.0):
    """The degradation ``omega`` of a softening law (:data:`SOFTENING`: ``p``, ``a2``, ``a3``,
    scalars or arrays that broadcast with ``d``; the linear law by default) and its
    derivatives: ``omega``, ``d omega / dd``, ``d2 omega / dd2``, ``d omega / da1``, ``d2
    omega / dd da1``."""
    d = np.clip(d, 0.0, 1.0)
    one = 1.0 - d
    if np.isscalar(p) and p == 2.0:
        a, da, dda = one * one, -2.0 * one, 2.0
    else:
        a = one**p
        da = -p * one ** (p - 1.0)
        dda = p * (p - 1.0) * one ** (p - 2.0)
    q = d * (1.0 + a2 * d + a2 * a3 * d * d)
    dq = 1.0 + 2.0 * a2 * d + 3.0 * a2 * a3 * d * d
    ddq = 2.0 * a2 + 6.0 * a2 * a3 * d
    s = a + a1 * q
    ds = da + a1 * dq
    s2 = s * s
    s3 = s2 * s
    num = da * q - a * dq
    om = a / s
    om_d = a1 * num / s2
    om_dd = a1 * ((dda * q - a * ddq) * s - 2.0 * num * ds) / s3
    om_a = -a * q / s2
    om_da = num * (s - 2.0 * a1 * q) / s3
    return om, om_d, om_dd, om_a, om_da


def _principal(eps: np.ndarray, elasticity: np.ndarray):
    """The largest principal stress at unit modulus of the strains ``eps`` (Voigt, ``(...,
    3)``) and its derivative with respect to them."""
    sig = eps @ elasticity
    mean = 0.5 * (sig[..., 0] + sig[..., 1])
    half = 0.5 * (sig[..., 0] - sig[..., 1])
    shear = sig[..., 2]
    radius = np.sqrt(half * half + shear * shear + 1e-300)
    grad = np.stack([0.5 + 0.5 * half / radius, 0.5 - 0.5 * half / radius, shear / radius], -1)
    return mean + radius, grad @ elasticity


def _splu(matrix):
    """The sparse LU factors of a symmetric matrix (minimum degree on its pattern, the
    pivots on the diagonal)."""
    return spla.splu(
        matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )


def _pattern(dofs: np.ndarray, size: int):
    """The CSR structure of the matrices assembled from element blocks on ``dofs`` (``(ne,
    k)``): ``indptr``, ``indices``, the position of each block entry in the data and the
    position of each diagonal entry."""
    k = dofs.shape[1]
    rows = np.repeat(dofs, k, axis=1).ravel().astype(np.int64)
    cols = np.tile(dofs, (1, k)).ravel().astype(np.int64)
    unique, inverse = np.unique(rows * size + cols, return_inverse=True)
    r, c = unique // size, unique % size
    indptr = np.zeros(size + 1, dtype=np.int64)
    np.add.at(indptr, r + 1, 1)
    indptr = np.cumsum(indptr)
    diagonal = np.searchsorted(unique, np.arange(size, dtype=np.int64) * (size + 1))
    return indptr, c.astype(np.int32), inverse.ravel(), diagonal


@dataclass(frozen=True)
class CohesiveSolid:
    """The solid of a cell (see the module): ``young`` ``E_0``, ``poisson``, ``toughness``
    ``G_0`` (critical energy release rate), ``strength`` ``f_0`` (tensile strength), the
    regularization ``length`` ``l`` (a length, at least two pixels), ``plane``
    (``"strain"`` or ``"stress"``), the ``residual`` stiffness ``k`` of a broken point, the
    floors of the void (fractions of ``E_0``, ``G_0``, ``f_0``) and the ``exponent`` ``p`` of
    the densities. The defaults are those of Berkovich and Buehler in units of a cell of unit
    width: ``E_0 = 210``, ``G_0 = 8e-4``, ``f_0 = 0.32`` (``l_ch = 1.64`` cells), ``l =
    0.025``."""

    young: float = 210.0
    poisson: float = 0.3
    toughness: float = 8.0e-4
    strength: float = 0.32
    length: float = 0.025
    plane: str = "strain"
    residual: float = 1e-9
    young_floor: float = 1e-9
    toughness_floor: float = 0.05
    strength_floor: float = 0.02
    exponent: float = 3.0

    def __post_init__(self) -> None:
        for name in ("young", "toughness", "strength", "length", "exponent"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name}: a positive value")
        if not -1.0 < self.poisson < 0.5:
            raise ValueError("poisson: in (-1, 0.5)")
        if self.plane not in PLANES:
            raise ValueError(f"plane: one of {PLANES}, got {self.plane!r}")
        for name in ("residual", "young_floor", "toughness_floor", "strength_floor"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name}: a fraction in (0, 1)")

    @classmethod
    def from_config(cls, spec) -> CohesiveSolid:
        """A :class:`CohesiveSolid` or a mapping of its fields."""
        if spec is None:
            return cls()
        if isinstance(spec, CohesiveSolid):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("solid: a mapping of young, poisson, toughness, strength, length...")
        known = set(cls.__dataclass_fields__)
        unknown = set(spec) - known
        if unknown:
            raise ValueError(f"solid: unknown keys {sorted(unknown)} (known: {sorted(known)})")
        return cls(**{k: (v if k == "plane" else float(v)) for k, v in spec.items()})

    @property
    def characteristic_length(self) -> float:
        """Irwin's length ``l_ch = E_0 G_0 / f_0^2`` of the solid."""
        return self.young * self.toughness / self.strength**2

    def elasticity(self) -> np.ndarray:
        """The stiffness at unit Young's modulus (Voigt, engineering shear) in plane strain or
        plane stress."""
        nu = self.poisson
        if self.plane == "strain":
            lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            mu = 0.5 / (1.0 + nu)
            return np.array([[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]])
        c = 1.0 / (1.0 - nu * nu)
        return c * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]])

    def fields(self, density, strength=None, toughness=None):
        """The modulus, toughness and strength of pixels of densities ``density`` (with the
        multipliers of the disorder), and their derivatives with respect to the density:
        ``(E, G_c, f_t, dE, dG_c, df_t)``."""
        rho = np.clip(np.asarray(density, dtype=float), 0.0, 1.0)
        p = self.exponent
        rp = rho**p
        drp = p * rho ** (p - 1.0)
        e0, g0, f0 = self.young, self.toughness, self.strength
        e_min, g_min, f_min = (
            e0 * self.young_floor,
            g0 * self.toughness_floor,
            f0 * self.strength_floor,
        )
        mg = 1.0 if toughness is None else np.asarray(toughness, dtype=float)
        mf = 1.0 if strength is None else np.asarray(strength, dtype=float)
        e = e_min + (e0 - e_min) * rp
        g = mg * (g_min + (g0 - g_min) * rp)
        f = mf * (f_min + (f0 - f_min) * rp)
        return e, g, f, (e0 - e_min) * drp, mg * (g0 - g_min) * drp, mf * (f0 - f_min) * drp


@dataclass
class _Elastic:
    """The elastic state of a damage: the damage, the unit fluctuation, the strains of the
    Gauss points per unit amplitude and the modulus along the loading."""

    d: np.ndarray
    u: np.ndarray
    eps: np.ndarray
    modulus: float


@dataclass
class CellFracture:
    """The fracture of a cell along a loading path (:meth:`FractureCell.run`): the
    ``direction`` of the uniaxial strain (degrees), the amplitudes ``strain`` and the stresses
    along the loading ``stress`` (``n . Sigma . n``) at the end of each step, from the origin,
    the ``modulus`` of the sound cell along the direction, the mean damage of the pixels
    weighted by their density (``damage``), the nodal damage at the end (``damage_field``,
    ``(nx, ny)``, the node of the lower left corner of each pixel) and the ``solid_fraction``
    (the mean density). The work and the peak stress are per unit area of the cell; the
    specific ones per unit area of solid."""

    direction: float
    strain: np.ndarray
    stress: np.ndarray
    modulus: float
    damage: np.ndarray
    damage_field: np.ndarray
    solid_fraction: float
    factorizations: int = 0
    _tape: dict | None = field(default=None, repr=False)

    @property
    def work(self) -> float:
        """The work done on the cell per unit area, ``int r de`` (trapezoids)."""
        return float(np.sum(0.5 * (self.stress[1:] + self.stress[:-1]) * np.diff(self.strain)))

    @property
    def peak(self) -> float:
        """The largest stress along the loading (the strength of the cell)."""
        return float(np.max(self.stress))

    @property
    def specific_work(self) -> float:
        return self.work / max(self.solid_fraction, 1e-12)

    @property
    def specific_peak(self) -> float:
        return self.peak / max(self.solid_fraction, 1e-12)

    def summary(self) -> dict:
        return {
            "direction": self.direction,
            "modulus": self.modulus,
            "peak": self.peak,
            "work": self.work,
            "specific_peak": self.specific_peak,
            "specific_work": self.specific_work,
            "solid_fraction": self.solid_fraction,
            "final_damage": float(self.damage[-1]),
        }


class FractureCell:
    """A periodic cell of the plane of ``shape`` = ``(nx, ny)`` square pixels, ``width``
    wide (pixels of side ``width / nx``), of the ``solid`` :class:`CohesiveSolid` (see the
    module). Arrays of pixels are ``(nx, ny)``, x first. ``damage_tol``: the projected
    gradient of the damage, relative to its scale, that ends the Newton iterations of a
    sweep."""

    def __init__(
        self,
        shape,
        width: float = 1.0,
        solid=None,
        *,
        damage_tol: float = 1e-10,
        damage_iterations: int = 60,
    ):
        nx, ny = (int(n) for n in shape)
        if nx < 2 or ny < 2:
            raise ValueError("shape: at least 2 x 2 pixels")
        if not (math.isfinite(width) and width > 0):
            raise ValueError("width: a positive length")
        self.shape = (nx, ny)
        self.width = float(width)
        self.h = self.width / nx
        self.height = self.h * ny
        self.area = self.width * self.height
        self.solid = CohesiveSolid.from_config(solid)
        if self.solid.length < 1.5 * self.h:
            log.warning(
                "fracture cell: the length %.3g is less than two pixels (%.3g): the cracks "
                "are not resolved",
                self.solid.length,
                self.h,
            )
        self.damage_tol = float(damage_tol)
        self.damage_iterations = int(damage_iterations)
        ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")

        def node(i, j):
            return (i % nx) * ny + (j % ny)

        conn = np.stack(
            [node(ix, iy), node(ix + 1, iy), node(ix + 1, iy + 1), node(ix, iy + 1)], -1
        )
        self.conn = conn.reshape(-1, 4)
        self.n_nodes = nx * ny
        self.edof = np.stack([2 * self.conn, 2 * self.conn + 1], -1).reshape(-1, 8)
        self.N, self.G, self.B, self.w = _bilinear(self.h)
        self.D = self.solid.elasticity()
        self.Kq = np.einsum("qki,kl,qlj->qij", self.B, self.D, self.B) * self.w
        self.L = np.einsum("qia,qib->ab", self.G, self.G) * self.w
        self.NN = np.einsum("qa,qb->qab", self.N, self.N)
        self._k_pattern = _pattern(self.edof, 2 * self.n_nodes)
        self._d_pattern = _pattern(self.conn, self.n_nodes)

    # -- assembly ------------------------------------------------------------------------------

    def _matrix(self, pattern, blocks: np.ndarray, size: int) -> sp.csr_matrix:
        indptr, indices, inverse, _ = pattern
        data = np.bincount(inverse, weights=blocks.ravel(), minlength=len(indices))
        return sp.csr_matrix((data, indices, indptr), shape=(size, size))

    def _nodal(self, values: np.ndarray, dofs: np.ndarray, size: int) -> np.ndarray:
        return np.bincount(dofs.ravel(), weights=values.ravel(), minlength=size)

    def _factor(self, d: np.ndarray, e_mod: np.ndarray, a1: np.ndarray):
        """The stiffness of the damage ``d`` (node 0 held by a spring, exact under the
        self-equilibrated loads of the cell) factorized, with the weights ``(omega + k) E`` of
        its Gauss points."""
        dq = d[self.conn] @ self.N.T
        ge = (_omega(dq, a1[:, None])[0] + self.solid.residual) * e_mod[:, None]
        size = 2 * self.n_nodes
        k = self._matrix(self._k_pattern, np.einsum("eq,qij->eij", ge, self.Kq), size)
        diag = self._k_pattern[3]
        k.data[diag[:2]] += float(np.mean(k.data[diag]))
        return _splu(k.tocsc()), ge

    def _elastic(self, d, e_mod, a1, eps_hat) -> tuple[_Elastic, object]:
        lu, ge = self._factor(d, e_mod, a1)
        fq = np.einsum("qki,kl,l->qi", self.B, self.D, eps_hat) * self.w
        f = self._nodal(np.einsum("eq,qi->ei", ge, fq), self.edof, 2 * self.n_nodes)
        u = lu.solve(-f)
        eps = eps_hat + np.einsum("qij,ej->eqi", self.B, u[self.edof])
        energy = np.einsum("eqi,ij,eqj->eq", eps, self.D, eps)
        modulus = float(np.sum(ge * energy) * self.w / self.area)
        return _Elastic(d, u, eps, modulus), lu

    # -- the damage ----------------------------------------------------------------------------

    def _damage_terms(self, d, hist, gc, a1, hessian: bool = True):
        ell = self.solid.length
        de = d[self.conn]
        dq = de @ self.N.T
        _, om_d, om_dd, _, _ = _omega(dq, a1[:, None])
        c = 2.0 / (math.pi * ell)
        loc = self.w * (om_d * hist + c * gc[:, None] * (1.0 - dq))
        ge = loc @ self.N + (2.0 * ell / math.pi) * gc[:, None] * (de @ self.L)
        g = self._nodal(ge, self.conn, self.n_nodes)
        if not hessian:
            return g, None
        hloc = self.w * (om_dd * hist - c * gc[:, None])
        blocks = np.einsum("eq,qab->eab", hloc, self.NN)
        blocks += (2.0 * ell / math.pi) * gc[:, None, None] * self.L
        return g, self._matrix(self._d_pattern, blocks, self.n_nodes)

    def _damage_energy(self, d, hist, gc, a1) -> float:
        ell = self.solid.length
        de = d[self.conn]
        dq = de @ self.N.T
        om = _omega(dq, a1[:, None])[0]
        local = self.w * (om * hist + gc[:, None] / math.pi * (2.0 * dq - dq * dq) / ell)
        grad = (gc * ell / math.pi) * np.einsum("ea,ab,eb->e", de, self.L, de)
        return float(local.sum() + grad.sum())

    def _minimize_damage(self, hist, lower, gc, a1, scale: float):
        """The damage that minimizes the energy at the history ``hist`` under ``lower <= d <=
        1`` (projected Newton with a backtracking line search), and its free nodes."""
        d = lower.copy()
        g, _ = self._damage_terms(d, hist, gc, a1, hessian=False)
        if not np.any((g < 0.0) & (d < 1.0)):
            return d, np.zeros(self.n_nodes, dtype=bool)
        tol = self.damage_tol * scale
        free = np.zeros(self.n_nodes, dtype=bool)
        for _ in range(self.damage_iterations):
            g, hess = self._damage_terms(d, hist, gc, a1)
            at_lo = d <= lower + 1e-14
            at_hi = d >= 1.0 - 1e-14
            free = ~((at_lo & (g >= 0.0)) | (at_hi & (g <= 0.0)))
            if not free.any() or np.abs(g[free]).max() <= tol:
                break
            idx = np.flatnonzero(free)
            hff = hess[idx][:, idx].tocsc()
            try:
                step = _splu(hff).solve(-g[idx])
                slope = float(g[idx] @ step)
            except RuntimeError:
                slope = math.inf
            if not (math.isfinite(slope) and slope < 0.0):
                step = -g[idx] / np.maximum(np.abs(hff.diagonal()), 1e-30)
                slope = float(g[idx] @ step)
            phi0 = self._damage_energy(d, hist, gc, a1)
            alpha = 1.0
            for _ in range(50):
                trial = d.copy()
                trial[idx] = np.clip(d[idx] + alpha * step, lower[idx], 1.0)
                change = trial[idx] - d[idx]
                drop = self._damage_energy(trial, hist, gc, a1) - phi0
                if drop <= 1e-4 * float(g[idx] @ change) + 1e-13 * abs(phi0):
                    break
                alpha *= 0.5
            d = trial
        else:
            log.warning("fracture cell: the damage of a sweep did not converge")
        btol = 1e-12
        free = (d > lower + btol) & (d < 1.0 - btol)
        return d, free

    # -- the path ------------------------------------------------------------------------------

    def _fields(self, density, strength, toughness):
        rho = np.asarray(density, dtype=float)
        if rho.shape != self.shape:
            raise ValueError(f"density: an array {self.shape} of the pixels, got {rho.shape}")
        if strength is not None and np.shape(strength) != self.shape:
            raise ValueError("strength: multipliers of the shape of the cell")
        if toughness is not None and np.shape(toughness) != self.shape:
            raise ValueError("toughness: multipliers of the shape of the cell")

        def flat(a):
            return None if a is None else np.asarray(a, dtype=float).ravel()

        e, g, f, de, dg, df = self.solid.fields(rho.ravel(), flat(strength), flat(toughness))
        a1 = 4.0 * e * g / (math.pi * self.solid.length * f * f)
        return rho.ravel(), e, g, f, a1, (de, dg, df)

    def run(
        self,
        density,
        direction: float = 0.0,
        *,
        strain: float = 0.02,
        steps: int = 20,
        sweeps: int = 2,
        strength=None,
        toughness=None,
        record: bool = False,
    ) -> CellFracture:
        """The fracture of the cell of densities ``density`` (``(nx, ny)``, in [0, 1]) under the
        uniaxial strain along ``direction`` (degrees) ramped to ``strain`` in ``steps`` steps
        of ``sweeps`` staggered sweeps, with the multipliers ``strength`` and ``toughness`` of
        the disorder (arrays of the pixels, or None). ``record`` keeps what
        :meth:`gradient` needs."""
        if steps < 1 or sweeps < 1:
            raise ValueError("steps, sweeps: at least 1")
        if not (math.isfinite(strain) and strain > 0):
            raise ValueError("strain: a positive amplitude")
        rho, e_mod, gc, ft, a1, _ = self._fields(density, strength, toughness)
        eps_hat = direction_strain(direction)
        nq = (self.n_nodes, 4)
        d = np.zeros(self.n_nodes)
        hist = np.zeros(nq)
        scale = 2.0 / (math.pi * self.solid.length) * float(np.max(gc)) * self.w
        events: list = []
        states: list = []

        def solve(dstate):
            state, _ = self._elastic(dstate, e_mod, a1, eps_hat)
            states.append(state)
            if record:
                events.append(("solve", len(states) - 1))
            return state

        state = solve(d)
        modulus = state.modulus
        weights = rho / max(float(rho.sum()), 1e-12)
        strains, stresses, damages = [0.0], [0.0], [0.0]
        for n in range(1, int(steps) + 1):
            e = float(strain) * n / steps
            for _ in range(int(sweeps)):
                if state.d is not d:
                    state = solve(d)
                s1, _ = _principal(state.eps, self.D)
                y = 0.5 * e * e * e_mod[:, None] * np.maximum(s1, 0.0) ** 2
                new_hist = np.maximum(hist, y)
                new_d, free = self._minimize_damage(new_hist, d, gc, a1, scale)
                if record:
                    events.append(
                        (
                            "sweep",
                            dict(
                                state=len(states) - 1,
                                e=e,
                                hist=hist,
                                y=y,
                                new_hist=new_hist,
                                lower=d,
                                d=new_d,
                                free=free,
                            ),
                        )
                    )
                hist = new_hist
                if np.array_equal(new_d, d):
                    new_d = d
                d = new_d
            if state.d is not d:
                state = solve(d)
            if record:
                events.append(("reaction", dict(state=len(states) - 1, e=e, step=n)))
            strains.append(e)
            stresses.append(e * state.modulus)
            damages.append(float(weights @ (d[self.conn] @ self.N.T).mean(axis=1)))
        tape = None
        if record:
            tape = dict(
                events=events,
                states=states,
                density=rho,
                fields=(e_mod, gc, ft, a1),
                eps_hat=eps_hat,
                multipliers=(strength, toughness),
            )
        return CellFracture(
            direction=float(direction),
            strain=np.array(strains),
            stress=np.array(stresses),
            modulus=modulus,
            damage=np.array(damages),
            damage_field=d.reshape(self.shape).copy(),
            solid_fraction=float(rho.mean()),
            factorizations=len(states),
            _tape=tape,
        )

    # -- the derivatives -----------------------------------------------------------------------

    def objective(
        self,
        result: CellFracture,
        objective: str = "work",
        *,
        temperature: float = 0.05,
        scale: float | None = None,
    ):
        """The value of the ``objective`` of a path and its weights on the stresses of its
        steps: ``work`` (trapezoids), ``peak`` (a smooth maximum, ``scale tau log mean
        exp(r_n / (scale tau))``, ``scale`` the peak by default and ``tau`` the
        ``temperature``) or ``modulus``."""
        r, e = result.stress, result.strain
        if objective == "work":
            de = np.diff(e)
            w = np.zeros_like(r)
            w[1:] += 0.5 * de
            w[:-1] += 0.5 * de
            w[0] = 0.0
            return float(w @ r), w
        if objective == "peak":
            s = float(scale) if scale is not None else max(float(r.max()), 1e-300)
            t = float(temperature) * s
            z = r[1:] / t
            zmax = float(z.max())
            p = np.exp(z - zmax)
            value = t * (zmax + math.log(p.mean()))
            w = np.zeros_like(r)
            w[1:] = p / p.sum()
            return float(value), w
        if objective == "modulus":
            return float(result.modulus), None
        raise ValueError(f"objective: one of {OBJECTIVES}, got {objective!r}")

    def _gE_cotangent(self, gbar, dstate, e_mod, a1, ebar, a1bar, dbar):
        dq = dstate[self.conn] @ self.N.T
        om, om_d, _, om_a, _ = _omega(dq, a1[:, None])
        ebar += np.sum(gbar * (om + self.solid.residual), axis=1)
        a1bar += np.sum(gbar * e_mod[:, None] * om_a, axis=1)
        dbar += self._nodal((gbar * e_mod[:, None] * om_d) @ self.N, self.conn, self.n_nodes)

    def gradient(
        self,
        result: CellFracture,
        objective: str = "work",
        *,
        temperature: float = 0.05,
        scale: float | None = None,
        fields: bool = False,
    ):
        """The value of the ``objective`` (:meth:`objective`) of a path run with ``record``
        and its derivative with respect to the densities of the pixels (``(nx, ny)``); with
        ``fields``, also those with respect to the modulus, toughness and strength of each
        pixel (a dict of arrays ``(nx, ny)``)."""
        tape = result._tape
        if tape is None:
            raise ValueError("gradient: run the path with record=True")
        value, weights = self.objective(result, objective, temperature=temperature, scale=scale)
        e_mod, gc, _, a1 = tape["fields"]
        states = tape["states"]
        ne, nn = len(e_mod), self.n_nodes
        ebar, gbar, a1bar = np.zeros(ne), np.zeros(ne), np.zeros(ne)
        dbar = np.zeros(nn)
        hbar = np.zeros((ne, 4))
        ubar = [None] * len(states)
        energy_w = self.w / self.area
        if objective == "modulus":
            eps = states[0].eps
            q = energy_w * np.einsum("eqi,ij,eqj->eq", eps, self.D, eps)
            self._gE_cotangent(q, states[0].d, e_mod, a1, ebar, a1bar, np.zeros(nn))
            return self._density_gradient(tape, value, ebar, gbar, a1bar, fields)
        ell = self.solid.length
        for kind, data in reversed(tape["events"]):
            if kind == "reaction":
                coef = weights[data["step"]] * data["e"]
                if coef == 0.0:
                    continue
                st = states[data["state"]]
                q = coef * energy_w * np.einsum("eqi,ij,eqj->eq", st.eps, self.D, st.eps)
                self._gE_cotangent(q, st.d, e_mod, a1, ebar, a1bar, dbar)
            elif kind == "solve":
                v = data
                if ubar[v] is None or not np.any(ubar[v]):
                    continue
                st = states[v]
                lu, _ = self._factor(st.d, e_mod, a1)
                lam = lu.solve(ubar[v])
                blam = np.einsum("qij,ej->eqi", self.B, lam[self.edof])
                q = -self.w * np.einsum("eqi,ij,eqj->eq", blam, self.D, st.eps)
                self._gE_cotangent(q, st.d, e_mod, a1, ebar, a1bar, dbar)
            else:
                st = states[data["state"]]
                new_d, lower, free = data["d"], data["lower"], data["free"]
                new_hist = data["new_hist"]
                idx = np.flatnonzero(free)
                dbar_lo = np.zeros(nn)
                at_lower = (~free) & (new_d <= lower + 1e-12)
                if idx.size and np.any(dbar[idx]):
                    _, hess = self._damage_terms(new_d, new_hist, gc, a1)
                    hff = hess[idx][:, idx].tocsc()
                    mu_f = _splu(hff).solve(dbar[idx])
                    mu = np.zeros(nn)
                    mu[idx] = mu_f
                    mu_e = mu[self.conn]
                    mu_q = mu_e @ self.N.T
                    dq = new_d[self.conn] @ self.N.T
                    _, om_d, _, _, om_da = _omega(dq, a1[:, None])
                    hbar -= self.w * om_d * mu_q
                    c = 2.0 / (math.pi * ell)
                    gbar -= np.sum(self.w * c * (1.0 - dq) * mu_q, axis=1)
                    gbar -= (2.0 * ell / math.pi) * np.einsum(
                        "ea,ab,eb->e", mu_e, self.L, new_d[self.conn]
                    )
                    a1bar -= np.sum(self.w * om_da * new_hist * mu_q, axis=1)
                    lo_idx = np.flatnonzero(at_lower)
                    if lo_idx.size:
                        dbar_lo[lo_idx] = dbar[lo_idx] - hess[lo_idx][:, idx] @ mu_f
                else:
                    dbar_lo[at_lower] = dbar[at_lower]
                dbar = dbar_lo
                grow = data["y"] > data["hist"]
                ybar = np.where(grow, hbar, 0.0)
                hbar = np.where(grow, 0.0, hbar)
                if np.any(ybar):
                    y, e = data["y"], data["e"]
                    ebar += np.sum(ybar * y, axis=1) / e_mod
                    s1, ds = _principal(st.eps, self.D)
                    sbar = ybar * e * e * e_mod[:, None] * np.maximum(s1, 0.0)
                    epsbar = sbar[..., None] * ds
                    v = data["state"]
                    contrib = self._nodal(
                        np.einsum("eqi,qij->ej", epsbar, self.B), self.edof, 2 * nn
                    )
                    ubar[v] = contrib if ubar[v] is None else ubar[v] + contrib
        return self._density_gradient(tape, value, ebar, gbar, a1bar, fields)

    def _density_gradient(self, tape, value, ebar, gbar, a1bar, fields):
        e_mod, gc, ft, a1 = tape["fields"]
        strength, toughness = tape["multipliers"]
        rho = tape["density"]
        e_tot = ebar + a1bar * a1 / e_mod
        g_tot = gbar + a1bar * a1 / gc
        f_tot = -2.0 * a1bar * a1 / ft

        def flat(a):
            return None if a is None else np.asarray(a, dtype=float).ravel()

        _, _, _, de, dg, df = self.solid.fields(rho, flat(strength), flat(toughness))
        grad = (e_tot * de + g_tot * dg + f_tot * df).reshape(self.shape)
        if not fields:
            return value, grad
        shape = self.shape
        return (
            value,
            grad,
            {
                "young": e_tot.reshape(shape),
                "toughness": g_tot.reshape(shape),
                "strength": f_tot.reshape(shape),
            },
        )


def path_gradient(
    cell: FractureCell,
    density,
    direction: float,
    strength,
    toughness,
    path: dict,
    objective: str = "work",
    temperature: float = 0.05,
    scale=None,
):
    """The objective of one path of ``cell`` and its derivative with respect to the
    densities (a function of its own, for the processes of a pool): ``(value, gradient,
    summary)``."""
    res = cell.run(density, direction, strength=strength, toughness=toughness, record=True, **path)
    value, grad = cell.gradient(res, objective, temperature=temperature, scale=scale)
    return value, grad, res.summary()
