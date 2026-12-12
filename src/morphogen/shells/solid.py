"""Layered shells in three dimensions, curved, of variable thickness and stiffness, by the
method of Ritz with variable kinematics (Oliveri and Weaver 2027).

**The volume.** A reference surface ``r(ξ1, ξ2)`` (:mod:`morphogen.shells.surfaces`) and
the thickness ``t(ξ1, ξ2)`` of the stack of layers along its unit normal ``n̂``, the sum of
the thicknesses of the layers (:class:`~morphogen.shells.materials.Layer`, from the bottom
up, each of its material, thickness and angle, varying over the surface), make the
volume ``R(ξ) = r + ½ t (ξ3 + ξ̄3) n̂``, ``ξ3`` in ``[-1, 1]``: the reference surface is the
middle of the stack (``offset`` ``ξ̄3 = 0``), its bottom face (``1``) or its top face
(``-1``), so that a laminate laid on a flat tool and thicker where its tows are sheared is
flat on one side. The layer ``l`` fills ``ξ3`` from ``-1 + 2 Σ_(m<l) t_m / t`` to the next
interface. The covariant basis ``G_i = ∂R/∂ξ_i`` (its Jacobian ``J``) needs the first and
second derivatives of the surface and the first ones of the thickness.

**The displacement** ``d = Σ_τ e_τ u_τ`` has its three components ``u_τ`` along the
orthonormal frame of the reference surface (``e1`` along ``r_1``, ``e3 = n̂``, ``e2 = e3 ×
e1``; or along the axes, ``components="cartesian"``), each a sum of products of Legendre
polynomials ``P_i(ξ1) P_j(ξ2) c_k(ξ3)`` of its own orders ``(I_τ, J_τ, K_τ)`` (the rows of
``orders``, the matrix ``R`` of the paper): ``K = 1, 1, 0`` is the kinematics of first-order
shear deformation (the normal displacement uniform through the thickness), ``3, 3, 0`` a
third-order one, ``K ≥ 1`` for all three a theory in three dimensions that turns the
normals rigidly. Through the thickness, ``c_k`` is a Legendre polynomial of ``ξ3`` over
the whole stack (one expansion, ``through="single"``, as in the paper) or, for layers of
fixed proportions, piecewise of the layers, continuous at their interfaces
(``through="layers"``: the hats of the interfaces and the bubbles ``P_k(ζ) - P_(k-2)(ζ)``
of each layer, the zigzag of thick laminates and sandwiches). The paper expands the
covariant components of the displacement; the components on the frame of the surface span
the same space as the orders grow, need no third derivatives of the surface, and stay
continuous where the thickness has a kink (sheared tows).

**The strains** are those of Green and Lagrange, ``E = ½ (H + Hᵀ + Hᵀ H)`` of the gradient
``H = ∂d/∂X``, linear in the derivatives of the coefficients through the frame and the
inverse Jacobian; each layer is linearly elastic in its axes (``m3`` normal to the
surface ``ξ3 = const``, ``m1`` turned by the angle of the layer from the projection of the
``reference`` direction), ``S = C E``. The total potential, integrated by Gauss and
Legendre over the intervals of ``ξ1`` and ``ξ2`` (split at the breaks of the surface and of
the fields) and through each layer, gives the internal forces and the tangent stiffness
``Bᵀ C B + Hᵀ(S ⊗ I) H``, assembled by sum factorization: the three directions contracted
one after the other, so that the cost grows with the square of the number of unknowns
times the points of one direction only.

**The supports** are penalties (springs of the stiffness ``penalty`` times the largest
Young's modulus, per unit area divided by a length ``ℓ``, per unit length, or times ``ℓ`` at
a point; ``ℓ`` the geometric mean of the mean thickness and of the size of the surface),
on the faces of the edges, on lines of them (a hinge on the middle surface)
or at points, on chosen Cartesian or frame components, prescribed displacements among
them (end shortening): ``R = Σ ω Φᵀ Π Φ``; their symmetric positive semi-definite matrix
keeps the symmetry of the stiffness. **The loads** are dead: tractions on faces (a pressure
normal to the undeformed surface), forces along lines and at points, and the prescribed
displacements, all proportional to the load factor.

* :meth:`Shell.static`: the linear response, or (``nonlinear``) Newton's method at the
  factor one.
* :meth:`Shell.buckling`: the linear state under the loads, its stresses ``S₀`` and the
  geometric stiffness ``Hᵀ(S₀ ⊗ I)H``; the factors of ``(K + R + λ K_G) φ = 0``.
* :meth:`Shell.frequencies`: the natural angular frequencies of ``(K + R) φ = ω² M φ``.
* :meth:`Shell.path`: the path of equilibrium in finite rotations (snap-through,
  snap-back) by the arc-length method (:mod:`morphogen.shells.continuation`), with probes
  of the displacements.

References: V. Oliveri, P. M. Weaver, Int. J. Mech. Sci. 334 (2027) 112324; E. Carrera,
Arch. Comput. Methods Eng. 10 (2003) 215; J. Yuan, S. M. Dickinson, J. Sound Vib. 159
(1992) 39 (the springs of the supports); E. Riks, Int. J. Solids Struct. 15 (1979) 529.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import LinAlgError, cho_factor, cho_solve, eigh

from morphogen.shells.continuation import ContinuationPath, arc_length, newton
from morphogen.shells.materials import Layer, bond
from morphogen.shells.paths import Field, breaks_of, evaluate
from morphogen.shells.surfaces import Surface

__all__ = ["KINEMATICS", "Shell", "ShellBuckling", "ShellPath", "ShellState", "orders"]

#: The kinematics by name: the orders through the thickness of the three components
KINEMATICS = {"fsdt": (1, 1, 0), "tsdt": (3, 3, 0)}
#: The edges and faces of a shell: the parameter and its value
EDGES = {"xi1-": (0, -1.0), "xi1+": (0, 1.0), "xi2-": (1, -1.0), "xi2+": (1, 1.0),
         "bottom": (2, -1.0), "top": (2, 1.0)}  # fmt: skip
#: The offsets of the reference surface by name
OFFSETS = {"middle": 0.0, "bottom": 1.0, "top": -1.0}
#: The Voigt map of the gradient of the displacement (row by row, ``3 a + b``) to the
#: linear strains (11, 22, 33, 23, 31, 12)
_M0 = np.zeros((6, 9))
for _row, _cols in enumerate(((0,), (4,), (8,), (5, 7), (6, 2), (1, 3))):
    _M0[_row, list(_cols)] = 1.0
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
#: The derivative of each atom along (ξ1, ξ2, ξ3): the value and the three first ones
_ATOM_DERIVATIVES = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))


def orders(kinematics, inplane=None) -> np.ndarray:
    """The orders ``(I, J, K)`` of the three components of the displacement (rows), the
    matrix ``R`` of the paper: ``orders("fsdt", 12)``, ``orders("tsdt", 12)`` (the normal
    component uniform through the thickness), ``orders(3, 12)`` (all three of order 3
    through it), ``orders([[12, 12, 3], [12, 12, 3], [12, 12, 2]])`` as it is; ``inplane``
    one order along both parameters, or two."""
    if isinstance(kinematics, str):
        if kinematics not in KINEMATICS:
            raise ValueError(f"kinematics: one of {', '.join(KINEMATICS)}, an order or a matrix")
        through = KINEMATICS[kinematics]
    elif np.ndim(kinematics) == 0:
        through = (int(kinematics),) * 3
    else:
        out = np.asarray(kinematics, dtype=int)
        if out.shape != (3, 3) or np.any(out < 0):
            raise ValueError("orders: a 3 x 3 matrix of orders (I, J, K) of the components")
        return out
    if inplane is None:
        raise ValueError("orders: the order in the plane of the shell")
    i, j = np.broadcast_to(np.asarray(inplane, dtype=int), (2,))
    return np.array([[i, j, k] for k in through], dtype=int)


_orders = orders  # (the shells' parameter of the same name hides the function)


def _gauss(lo: float, hi: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    g, w = legendre.leggauss(int(count))
    return lo + 0.5 * (hi - lo) * (g + 1.0), 0.5 * (hi - lo) * w


def _rule(cuts, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss and Legendre on [-1, 1], the intervals split at ``cuts``."""
    nodes = [-1.0, *sorted(c for c in cuts if -1.0 + 1e-12 < c < 1.0 - 1e-12), 1.0]
    points, weights = [], []
    for lo, hi in itertools.pairwise(nodes):
        p, w = _gauss(lo, hi, count)
        points.append(p)
        weights.append(w)
    return np.concatenate(points), np.concatenate(weights)


def _legendre(order: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Legendre polynomials ``P_0 ... P_order`` and their derivatives at ``x``:
    arrays ``(..., order + 1)``."""
    x = np.asarray(x, dtype=float)
    values = legendre.legvander(x, int(order))
    eye = np.eye(int(order) + 1)
    first = np.stack([legendre.legval(x, legendre.legder(c)) for c in eye], axis=-1)
    return values, first


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.cross(a, b)


def _unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(v, axis=-1)
    return v / norm[..., None], norm


@dataclass
class _Grid:
    """Points of the shell on a tensor grid: ``n1`` values of ``ξ1``, ``n2`` of ``ξ2`` and,
    at each pair, ``nt`` of ``ξ3`` (``layer`` the layer of each); their weights in the
    parameters and the bases of the components there."""

    xi1: np.ndarray
    xi2: np.ndarray
    xi3: np.ndarray  # (n1, n2, nt)
    weights: np.ndarray  # (n1, n2, nt)
    layer: np.ndarray  # (n1, n2, nt)
    a: list = field(default_factory=list)  # per component: (2, n1, I + 1)
    b: list = field(default_factory=list)  # per component: (2, n2, J + 1)
    c: list = field(default_factory=list)  # per component: (2, n1, n2, nt, K + 1)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.xi3.shape


@dataclass
class ShellState:
    """A state of a shell: the ``coefficients`` of its displacement, the load ``factor``
    and whether it was computed in finite rotations (``nonlinear``)."""

    shell: Shell = field(repr=False)
    coefficients: np.ndarray = field(repr=False)
    factor: float = 1.0
    nonlinear: bool = False

    def displacement(self, xi) -> np.ndarray:
        """The displacements (Cartesian, ``(n, 3)``) at the points of parameters ``xi``
        (``(n, 3)``: ``ξ1``, ``ξ2``, ``ξ3``)."""
        return self.shell.displacement(self.coefficients, xi)

    def position(self, xi) -> np.ndarray:
        """The points of parameters ``xi`` in the deformed shell."""
        return self.shell.position(xi) + self.displacement(xi)

    def stress(self, xi, *, kind: str = "cauchy", axes: str = "global") -> np.ndarray:
        """The stresses (Voigt 11, 22, 33, 23, 31, 12) at the points of parameters ``xi``:
        Cauchy's (``kind="cauchy"``) or the second Piola-Kirchhoff (``"pk2"``), in the axes
        of the structure (``axes="global"``) or of the material of each point
        (``"material"``: along and across its fibres, through the thickness)."""
        return self.shell.stress(self.coefficients, xi, nonlinear=self.nonlinear, kind=kind,
                                 axes=axes)  # fmt: skip

    def grid(self, count: int = 21, xi3: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The points of the surface ``ξ3 = const`` on a grid of ``count x count`` values of
        the parameters, undeformed and their displacements (``(count, count, 3)`` each, the
        first index along ``ξ1``)."""
        s = np.linspace(-1.0, 1.0, int(count))
        a, b = np.meshgrid(s, s, indexing="ij")
        xi = np.stack([a.ravel(), b.ravel(), np.full(a.size, float(xi3))], axis=1)
        shape = (int(count), int(count), 3)
        return self.shell.position(xi).reshape(shape), self.displacement(xi).reshape(shape)


@dataclass
class ShellBuckling:
    """The buckling of a shell: its load ``factors`` (increasing), its ``modes``
    (coefficient vectors, columns) and the state before buckling (``prebuckling``)."""

    factors: np.ndarray
    modes: np.ndarray = field(repr=False)
    prebuckling: ShellState | None = field(default=None, repr=False)


@dataclass
class ShellPath:
    """The path of a shell under growing loads: its load ``factors``, its ``states``, the
    displacements of its ``probes`` (``{name: array along the path}``), the iterations of
    each step and why it stopped (``reason``)."""

    factors: np.ndarray
    states: list = field(repr=False)
    probes: dict
    iterations: list
    reason: str


class Shell:
    """A layered shell in three dimensions (see the module): its reference ``surface``,
    its ``layers`` (from the bottom up), the ``orders`` of its displacement
    (:func:`orders`), the ``offset`` of the reference surface (``"middle"``,
    ``"bottom"``, ``"top"`` or ``ξ̄3``), the expansion ``through`` the thickness
    (``"single"`` or ``"layers"``), the components of the displacement (``"frame"`` of the
    surface or ``"cartesian"``), the ``reference`` direction of the angles of the layers,
    the Gauss ``points`` per interval along ``ξ1``, ``ξ2`` and per layer through the
    thickness (by default the orders plus three), more ``breaks`` of the quadrature
    (``{"xi1": [...], "xi2": [...]}``), and the ``penalty`` of the supports.
    ``plane_stress``: ``σ33 = 0`` in the axes of each layer (by default when the normal
    displacement is uniform through the thickness, as the paper does: its strain is then
    zero, and the full law would lock); ``shear_correction``: the factor of the transverse
    shear moduli (by default 5/6 for the kinematics of the first order, one otherwise)."""

    def __init__(self, surface: Surface, layers, orders, *, offset="middle",
                 through: str = "single", components: str = "frame", reference=(1.0, 0.0, 0.0),
                 points=None, breaks=None, penalty: float = 1e5, plane_stress=None,
                 shear_correction=None) -> None:  # fmt: skip
        if not isinstance(surface, Surface):
            raise ValueError("Shell: a reference surface (morphogen.shells.surfaces)")
        self.surface = surface
        self.layers = [layer if isinstance(layer, Layer) else Layer(*layer) for layer in layers]
        if not self.layers:
            raise ValueError("Shell: one layer at least")
        self.orders = _orders(orders)
        if isinstance(offset, str) and offset not in OFFSETS:
            raise ValueError(f"offset: one of {', '.join(OFFSETS)}, or a number in [-1, 1]")
        self.offset = float(OFFSETS[offset]) if isinstance(offset, str) else float(offset)
        if not -1.0 <= self.offset <= 1.0:
            raise ValueError("offset: in [-1, 1]")
        if through not in ("single", "layers"):
            raise ValueError("through: 'single' or 'layers'")
        if components not in ("frame", "cartesian"):
            raise ValueError("components: 'frame' or 'cartesian'")
        self.through, self.components = through, components
        ref = np.asarray(reference, dtype=float).reshape(3)
        self.reference = ref / np.linalg.norm(ref)
        self.penalty = float(penalty)
        count_layers = len(self.layers)
        self.shapes = []  # (the numbers of functions along ξ1, ξ2 and through the thickness)
        for i_, j_, k_ in self.orders:
            through_count = k_ + 1
            if through == "layers":
                through_count = 1 if k_ == 0 else (count_layers + 1) + count_layers * (k_ - 1)
            self.shapes.append((int(i_) + 1, int(j_) + 1, int(through_count)))
        self.sizes = [int(np.prod(shape)) for shape in self.shapes]
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.dofs = int(self.offsets[-1])
        top = int(self.orders[:, :2].max())
        counts = np.broadcast_to(np.asarray(points if points is not None else
                                            (top + 3, top + 3, int(self.orders[:, 2].max()) + 3),
                                            dtype=int), (3,))  # fmt: skip
        self.counts = tuple(int(c) for c in counts)
        cuts = {"xi1": set(), "xi2": set()}
        for source in (dict(surface.breaks), dict(breaks or {}), self._field_breaks()):
            for key, values in source.items():
                if key in cuts:
                    cuts[key].update(float(v) for v in values)
        self._cuts = cuts
        self._materials = [layer.material for layer in self.layers]
        normal_uniform = int(self.orders[2, 2]) == 0
        self.plane_stress = normal_uniform if plane_stress is None else bool(plane_stress)
        if shear_correction is None:
            first_order = normal_uniform and all(int(k) == 1 for k in self.orders[:2, 2])
            shear_correction = 5.0 / 6.0 if first_order else 1.0
        self.shear_correction = float(shear_correction)
        self._stiffness = [self._reduced(m.stiffness()) for m in self._materials]
        self.young = max(m.young_reference() for m in self._materials)
        x1, w1 = _rule(cuts["xi1"], self.counts[0])
        x2, w2 = _rule(cuts["xi2"], self.counts[1])
        self._proportional = self._check_proportions(x1, x2)
        if self.through == "layers" and not self._proportional:
            raise ValueError("through='layers': layers in fixed proportions of the thickness")
        self.volume = self._grid(x1, w1, x2, w2, None)
        self.thickness_mean = float(np.average(self._thickness(x1[:, None] + 0 * x2,
                                                               0 * x1[:, None] + x2)[0],
                                               weights=np.outer(w1, w2)))  # fmt: skip
        self._geo = self._geometry(self.volume, materials=True)
        jac = self._geo["jacobian"]
        area = float(
            np.sum(
                np.outer(w1, w2)
                * np.linalg.norm(_cross(jac[:, :, 0, :, 0], jac[:, :, 0, :, 1]), axis=-1)
            )
        )
        #: the length of the penalties: the geometric mean of the thickness and of the size
        self.length = float(np.sqrt(self.thickness_mean * np.sqrt(area)))
        self._klin = None
        self._supports: list = []
        self._loads: list = []

    def _reduced(self, c: np.ndarray) -> np.ndarray:
        """The stiffness of a layer in its axes as the kinematics use it: with the normal
        displacement uniform through the thickness, plane stress (``σ33 = 0`` condensed out:
        no locking by the Poisson effect), and the transverse shear times the correction
        (5/6 for the first order)."""
        c = np.array(c, dtype=float)
        if self.plane_stress:
            c = c - np.outer(c[:, 2], c[2, :]) / c[2, 2]
            c[2, :] = c[:, 2] = 0.0
        for i in (3, 4):
            c[i, 3:5] *= self.shear_correction
        return 0.5 * (c + c.T)

    # -- the fields of the layers -------------------------------------------------------------

    def _field_breaks(self) -> dict:
        """The breaks of the parametric fields of the layers, and those of the fields of
        the points mapped by a plane."""
        fields = [layer.thickness for layer in self.layers] + [layer.angle for layer in self.layers]
        out: dict = {"xi1": set(), "xi2": set()}
        for f in fields:
            if not isinstance(f, Field):
                continue
            if f.parametric:
                for key in ("xi1", "xi2"):
                    out[key].update(f.breaks.get(key, ()))
                continue
            for axis, places in breaks_of(f).items():
                for place in places:
                    if axis in ("x", "y"):
                        mapped = self.surface.parameters(np.array(place), np.array(place))
                        if mapped is not None:
                            out["xi1" if axis == "x" else "xi2"].add(
                                float(mapped[0 if axis == "x" else 1])
                            )
        return out

    def _value(self, value, xi1, xi2, points) -> np.ndarray:
        """A field of a layer (number, function of the points, field) at parameters."""
        if isinstance(value, Field) and value.parametric:
            return evaluate(value, xi1, xi2, xi=(xi1, xi2))
        return evaluate(value, points[..., 0], points[..., 1], points[..., 2])

    def _thickness(self, xi1, xi2) -> tuple[np.ndarray, np.ndarray]:
        """The total thickness and the thicknesses of the layers ``(L, ...)`` at the
        parameters."""
        xi1, xi2 = np.broadcast_arrays(np.asarray(xi1, dtype=float), np.asarray(xi2, dtype=float))
        shape = xi1.shape
        points = self.surface.points(xi1.ravel(), xi2.ravel()).reshape(*shape, 3)
        t = np.stack([self._value(layer.thickness, xi1, xi2, points) for layer in self.layers])
        if np.any(t <= 0.0) or not np.all(np.isfinite(t)):
            raise ValueError("Shell: a layer of zero, negative or infinite thickness")
        return t.sum(axis=0), t

    def _thickness_gradient(self, a, b, step: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """The derivatives of the thickness by the parameters (central differences, one-sided
        at the edges of the surface)."""
        out = []
        for axis in (0, 1):
            lo = [a.copy(), b.copy()]
            hi = [a.copy(), b.copy()]
            hi[axis] = np.minimum(hi[axis] + step, 1.0)
            lo[axis] = np.maximum(lo[axis] - step, -1.0)
            out.append((self._thickness(*hi)[0] - self._thickness(*lo)[0]) / (hi[axis] - lo[axis]))
        return out[0], out[1]

    def _check_proportions(self, x1, x2) -> bool:
        a, b = np.meshgrid(x1, x2, indexing="ij")
        total, layers = self._thickness(a, b)
        fractions = layers / total
        return bool(np.all(np.abs(fractions - fractions[:, :1, :1]) < 1e-10))

    # -- the grids and their bases ------------------------------------------------------------

    def _interfaces(self, xi1, xi2) -> np.ndarray:
        """The parameters ``ξ3`` of the interfaces of the layers ``(..., L + 1)``."""
        total, layers = self._thickness(xi1, xi2)
        out = (
            -1.0 + 2.0 * np.concatenate([np.zeros((1, *total.shape)), np.cumsum(layers, 0)]) / total
        )
        return np.moveaxis(out, 0, -1)

    def _through(self, k: int, xi3: np.ndarray, layer: np.ndarray, interfaces: np.ndarray):
        """The functions of order ``k`` through the thickness and their derivatives by
        ``ξ3`` at ``xi3`` (in the layers ``layer``; ``interfaces`` at the same points)."""
        if self.through == "single" or k == 0:
            if self.through == "layers" and k == 0:
                return np.ones((*xi3.shape, 1)), np.zeros((*xi3.shape, 1))
            return _legendre(k, xi3)
        count_layers = interfaces.shape[-1] - 1
        z0 = np.take_along_axis(interfaces, layer[..., None], -1)[..., 0]
        z1 = np.take_along_axis(interfaces, layer[..., None] + 1, -1)[..., 0]
        zeta = 2.0 * (xi3 - z0) / (z1 - z0) - 1.0
        scale = 2.0 / (z1 - z0)
        n = (count_layers + 1) + count_layers * (k - 1)
        values = np.zeros((*xi3.shape, n))
        first = np.zeros((*xi3.shape, n))
        index = np.indices(xi3.shape)
        for end, (value, slope) in enumerate((((1.0 - zeta) / 2, -0.5), ((1.0 + zeta) / 2, 0.5))):
            column = layer + end
            values[(*index, column)] = value
            first[(*index, column)] = slope * scale
        p, dp = _legendre(k, zeta)
        for order in range(2, k + 1):
            column = (count_layers + 1) + layer * (k - 1) + (order - 2)
            values[(*index, column)] = p[..., order] - p[..., order - 2]
            first[(*index, column)] = (dp[..., order] - dp[..., order - 2]) * scale
        return values, first

    def _grid(self, x1, w1, x2, w2, xi3_fixed, *, points3=None) -> _Grid:
        """The grid of the parameters ``x1`` and ``x2`` and, at each pair, the Gauss points
        of every layer through the thickness (or the one value ``xi3_fixed``)."""
        a, b = np.meshgrid(x1, x2, indexing="ij")
        interfaces = self._interfaces(a, b)  # (n1, n2, L + 1)
        count = len(self.layers)
        if xi3_fixed is None:
            n3 = int(points3 or self.counts[2])
            g, w = legendre.leggauss(n3)
            lo, hi = interfaces[..., :-1], interfaces[..., 1:]  # (n1, n2, L)
            xi3 = lo[..., None] + 0.5 * (hi - lo)[..., None] * (g + 1.0)  # (n1, n2, L, n3)
            w3 = 0.5 * (hi - lo)[..., None] * w
            layer = np.broadcast_to(np.arange(count)[:, None], (count, n3))
            xi3 = xi3.reshape(*a.shape, count * n3)
            w3 = w3.reshape(*a.shape, count * n3)
            layer = np.broadcast_to(layer.reshape(-1), xi3.shape).copy()
        else:
            xi3 = np.full((*a.shape, 1), float(xi3_fixed))
            w3 = np.ones_like(xi3)
            layer = np.searchsorted(interfaces[0, 0, 1:-1], float(xi3_fixed), side="right")
            layer = np.full(xi3.shape, layer, dtype=int)
            if not self._proportional:  # (the layer of the value at each pair)
                for i in range(a.shape[0]):
                    for j in range(a.shape[1]):
                        layer[i, j, 0] = np.searchsorted(interfaces[i, j, 1:-1], float(xi3_fixed),
                                                         side="right")  # fmt: skip
        weights = w1[:, None, None] * w2[None, :, None] * w3
        grid = _Grid(np.asarray(x1, float), np.asarray(x2, float), xi3, weights, layer.astype(int))
        inter = np.broadcast_to(interfaces[:, :, None, :], (*xi3.shape, count + 1))
        for i_, j_, k_ in self.orders:
            pa, da = _legendre(i_, grid.xi1)
            pb, db = _legendre(j_, grid.xi2)
            pc, dc = self._through(int(k_), xi3, grid.layer, inter)
            grid.a.append(np.stack([pa, da]))
            grid.b.append(np.stack([pb, db]))
            grid.c.append(np.stack([pc, dc]))
        return grid

    def _points_grid(self, xi) -> list[_Grid]:
        """One grid per point of parameters ``xi`` (``(n, 3)``)."""
        xi = np.asarray(xi, dtype=float).reshape(-1, 3)
        return [
            self._grid(np.array([p[0]]), np.ones(1), np.array([p[1]]), np.ones(1), p[2]) for p in xi
        ]

    # -- the geometry ---------------------------------------------------------------------------

    def _geometry(self, grid: _Grid, *, materials: bool = False) -> dict:
        """The points, the covariant basis, its determinant and inverse, the frame of the
        components and its derivatives, and (``materials``) the stiffness and density of
        the layers in the axes of the structure, at the points of a grid."""
        n1, n2, _nt = grid.shape
        a, b = np.meshgrid(grid.xi1, grid.xi2, indexing="ij")
        r, r1, r2, r11, r12, r22 = (
            v.reshape(n1, n2, 3) for v in self.surface.evaluate(a.ravel(), b.ravel())
        )
        normal = _cross(r1, r2)
        nhat, nnorm = _unit(normal)
        proj = np.eye(3) - nhat[..., :, None] * nhat[..., None, :]
        dn1 = np.einsum("pqij,pqj->pqi", proj, _cross(r11, r2) + _cross(r1, r12)) / nnorm[..., None]
        dn2 = np.einsum("pqij,pqj->pqi", proj, _cross(r12, r2) + _cross(r1, r22)) / nnorm[..., None]
        t, _ = self._thickness(a, b)
        t1, t2 = self._thickness_gradient(a, b)
        s = (grid.xi3 + self.offset)[..., None]  # (n1, n2, nt, 1)
        half = 0.5 * t[..., None, None]
        position = r[:, :, None] + half * s * nhat[:, :, None]
        g1 = r1[:, :, None] + 0.5 * s * (t1[..., None] * nhat + t[..., None] * dn1)[:, :, None]
        g2 = r2[:, :, None] + 0.5 * s * (t2[..., None] * nhat + t[..., None] * dn2)[:, :, None]
        g3 = np.broadcast_to((0.5 * t[..., None] * nhat)[:, :, None], g1.shape)
        jac = np.stack([g1, g2, g3], axis=-1)  # (columns: G1, G2, G3)
        det = np.linalg.det(jac)
        if np.any(det <= 0.0):
            raise ValueError("Shell: the volume folds on itself (a thickness beyond the radius "
                             "of curvature, or a surface turned inside out)")  # fmt: skip
        inverse = np.linalg.inv(jac)  # (rows: the contravariant G^1, G^2, G^3)
        if self.components == "frame":
            e1, n1norm = _unit(r1)
            e3 = nhat
            e2 = _cross(e3, e1)
            p1 = np.eye(3) - e1[..., :, None] * e1[..., None, :]
            de1 = [np.einsum("pqij,pqj->pqi", p1, d) / n1norm[..., None] for d in (r11, r12)]
            de3 = [dn1, dn2]
            de2 = [_cross(de3[k], e1) + _cross(e3, de1[k]) for k in range(2)]
            frame = np.stack([e1, e2, e3], axis=2)  # (n1, n2, τ, 3)
            dframe = np.stack(
                [np.stack([de1[k], de2[k], de3[k]], axis=2) for k in range(2)], axis=2
            )
        else:
            frame = np.broadcast_to(np.eye(3), (n1, n2, 3, 3)).copy()
            dframe = np.zeros((n1, n2, 2, 3, 3))
        out = {"position": position, "jacobian": jac, "det": det, "inverse": inverse,
               "frame": frame, "dframe": dframe, "normal": nhat, "thickness": t}  # fmt: skip
        if materials:
            out.update(self._materials_at(grid, a, b, r, g1, g2))
        return out

    def _materials_at(self, grid, a, b, r, g1, g2) -> dict:
        """The stiffness ``(n1, n2, nt, 6, 6)`` and density of the layers at the points:
        each turned into the axes of its fibres (``m3`` normal to the surfaces ``ξ3 =
        const``, ``m1`` at its angle from the projection of the reference direction)."""
        m3, _ = _unit(_cross(g1, g2))
        m0 = self.reference - (m3 @ self.reference)[..., None] * m3
        m0, norm = _unit(m0)
        if np.any(norm < 1e-6):
            raise ValueError("Shell: the reference direction of the angles is normal to the shell")
        c = np.zeros((*grid.shape, 6, 6))
        rho = np.zeros(grid.shape)
        for l_, layer in enumerate(self.layers):
            mask = grid.layer == l_
            if not mask.any():
                continue
            theta = np.radians(self._value(layer.angle, a, b, r))  # (n1, n2)
            theta = np.broadcast_to(theta[..., None], grid.shape)[mask]
            z = m3[mask]
            x0 = m0[mask]
            m1 = np.cos(theta)[:, None] * x0 + np.sin(theta)[:, None] * _cross(z, x0)
            m2 = _cross(z, m1)
            rotation = np.stack([m1, m2, z], axis=-1)
            q = bond(rotation)
            c[mask] = q @ self._stiffness[l_] @ np.swapaxes(q, -1, -2)
            rho[mask] = self._materials[l_].density
        return {"stiffness": c, "density": rho}

    def _gradient_map(self, geo: dict) -> np.ndarray:
        """The map ``L`` of the atoms (``u_τ``, ``∂u_τ/∂ξ_j``: index ``4 τ + α``) to the
        gradient of the displacement ``H = ∂d/∂X`` (row by row) at each point."""
        frame, dframe, inv = geo["frame"], geo["dframe"], geo["inverse"]
        shape = inv.shape[:3]
        out = np.zeros((*shape, 9, 12))
        contra = [inv[..., j, :] for j in range(3)]  # G^j (n1, n2, nt, 3)
        for tau in range(3):
            e = frame[:, :, None, tau, :]
            d1 = dframe[:, :, None, 0, tau, :]
            d2 = dframe[:, :, None, 1, tau, :]
            value = (
                d1[..., :, None] * contra[0][..., None, :]
                + d2[..., :, None] * contra[1][..., None, :]
            )
            out[..., 4 * tau] = value.reshape((*shape, 9))
            for j in range(3):
                out[..., 4 * tau + 1 + j] = (e[..., :, None] * contra[j][..., None, :]).reshape(
                    (*shape, 9)
                )
        return out

    # -- the assembly by sum factorization -----------------------------------------------------

    def _evaluate(self, grid: _Grid, coefficients: np.ndarray) -> np.ndarray:
        """The atoms (``u_τ`` and its derivatives by the parameters) at the points of a grid:
        ``(n1, n2, nt, 12)``."""
        out = np.zeros((*grid.shape, 12))
        for tau in range(3):
            c = coefficients[self.offsets[tau] : self.offsets[tau + 1]].reshape(self.shapes[tau])
            x = [np.einsum("pi,ijk->pjk", grid.a[tau][d], c) for d in (0, 1)]
            for alpha, (d1, d2, d3) in enumerate(_ATOM_DERIVATIVES):
                y = np.einsum("qj,pjk->pqk", grid.b[tau][d2], x[d1])
                out[..., 4 * tau + alpha] = np.einsum("pqtk,pqk->pqt", grid.c[tau][d3], y)
        return out

    def _vector(self, grid: _Grid, values: np.ndarray) -> np.ndarray:
        """``Σ_points values · atoms`` of the values ``(n1, n2, nt, 12)`` (weights in)."""
        out = np.zeros(self.dofs)
        for tau in range(3):
            acc = 0.0
            for alpha, (d1, d2, d3) in enumerate(_ATOM_DERIVATIVES):
                v = values[..., 4 * tau + alpha]
                if not np.any(v):
                    continue
                u = np.einsum("pqt,pqtk->pqk", v, grid.c[tau][d3])
                w = np.einsum("pqk,qj->pjk", u, grid.b[tau][d2])
                acc = acc + np.einsum("pjk,pi->ijk", w, grid.a[tau][d1])
            if not np.isscalar(acc):
                out[self.offsets[tau] : self.offsets[tau + 1]] = np.ravel(acc)
        return out

    def _matrix(self, grid: _Grid, p: np.ndarray) -> np.ndarray:
        """``Σ_points atomsᵀ P atoms`` of the point matrices ``p`` (``(n1, n2, nt, 12, 12)``,
        weights in), assembled direction by direction."""
        k = np.zeros((self.dofs, self.dofs))
        scale = float(np.abs(p).max()) if p.size else 0.0
        if scale == 0.0:
            return k
        n1 = grid.shape[0]
        for tau in range(3):
            for sigma in range(tau, 3):
                it, jt, kt = self.shapes[tau]
                is_, js, ks = self.shapes[sigma]
                groups: dict = {}
                for alpha, (a1, a2, a3) in enumerate(_ATOM_DERIVATIVES):
                    for beta, (b1, b2, b3) in enumerate(_ATOM_DERIVATIVES):
                        w = p[..., 4 * tau + alpha, 4 * sigma + beta]
                        if not np.any(np.abs(w) > 1e-15 * scale):
                            continue
                        ca = grid.c[tau][a3] * w[..., None]  # (n1, n2, nt, kt)
                        t1 = np.matmul(
                            np.swapaxes(ca, -1, -2), grid.c[sigma][b3]
                        )  # (n1, n2, kt, ks)
                        bb = (
                            grid.b[tau][a2][:, :, None] * grid.b[sigma][b2][:, None, :]
                        )  # (n2, jt, js)
                        t2 = np.einsum("qjm,pqkn->pjmkn", bb, t1, optimize=True)
                        key = (a1, b1)
                        groups[key] = t2 if key not in groups else groups[key] + t2
                block = np.zeros((it * jt * kt, is_ * js * ks))
                for (a1, b1), t2 in groups.items():
                    aa = grid.a[tau][a1][:, :, None] * grid.a[sigma][b1][:, None, :]  # (n1, it, is)
                    full = aa.reshape(n1, -1).T @ t2.reshape(n1, -1)  # (it is, jt js kt ks)
                    full = full.reshape(it, is_, jt, js, kt, ks).transpose(0, 2, 4, 1, 3, 5)
                    block += full.reshape(it * jt * kt, is_ * js * ks)
                rows = slice(self.offsets[tau], self.offsets[tau + 1])
                cols = slice(self.offsets[sigma], self.offsets[sigma + 1])
                k[rows, cols] += block
                if sigma != tau:
                    k[cols, rows] += block.T
        return 0.5 * (k + k.T)

    # -- the energies ----------------------------------------------------------------------------

    def _weights(self) -> np.ndarray:
        return self.volume.weights * self._geo["det"]

    def _strain_parts(self, atoms: np.ndarray, nonlinear: bool):
        """The gradient ``h``, the map ``M`` of its variations to those of the strains, and
        the strains (Voigt) at the volume points."""
        lmap = self._lmap()
        h = np.einsum("pqtij,pqtj->pqti", lmap, atoms)
        m = np.broadcast_to(_M0, (*h.shape[:3], 6, 9)).copy()
        if nonlinear:  # (δE = (M0 + M1(h)) δh, E = (M0 + M1(h) / 2) h)
            m1 = np.zeros_like(m)
            for row, (i, j) in enumerate(_PAIRS):
                for a in range(3):
                    if i == j:
                        m1[..., row, 3 * a + i] += h[..., 3 * a + i]
                    else:
                        m1[..., row, 3 * a + i] += h[..., 3 * a + j]
                        m1[..., row, 3 * a + j] += h[..., 3 * a + i]
            strain = np.einsum("pqtij,pqtj->pqti", m + 0.5 * m1, h)
            return h, m + m1, strain
        strain = np.einsum("ij,pqtj->pqti", _M0, h)
        return h, m, strain

    def _lmap(self) -> np.ndarray:
        if "lmap" not in self._geo:
            self._geo["lmap"] = self._gradient_map(self._geo)
        return self._geo["lmap"]

    def _point_stiffness(self, m: np.ndarray) -> np.ndarray:
        """The point matrices ``Lᵀ Mᵀ C M L`` times the weights."""
        lmap, c, w = self._lmap(), self._geo["stiffness"], self._weights()
        b = np.einsum("pqtij,pqtjk->pqtik", m, lmap)  # (6 x 12)
        p = np.einsum("pqtji,pqtjk,pqtkl->pqtil", b, c, b, optimize=True)
        return p * w[..., None, None]

    def _point_geometric(self, stress: np.ndarray, weighted: bool = True) -> np.ndarray:
        """The point matrices ``Lᵀ (S ⊗ I) L`` of the stresses (Voigt), times the weights."""
        lmap = self._lmap()
        tensor = np.zeros((*stress.shape[:3], 3, 3))
        for row, (i, j) in enumerate(_PAIRS):
            tensor[..., i, j] = stress[..., row]
            tensor[..., j, i] = stress[..., row]
        g = np.einsum("ab,pqtij->pqtaibj", np.eye(3), tensor).reshape((*stress.shape[:3], 9, 9))
        p = np.einsum("pqtji,pqtjk,pqtkl->pqtil", lmap, g, lmap, optimize=True)
        return p * self._weights()[..., None, None] if weighted else p

    def stiffness(self) -> np.ndarray:
        """The linear stiffness matrix (small strains)."""
        if self._klin is None:
            m = np.broadcast_to(_M0, (*self.volume.shape, 6, 9))
            self._klin = self._matrix(self.volume, self._point_stiffness(m))
        return self._klin

    def mass(self) -> np.ndarray:
        """The mass matrix (the densities of the layers)."""
        rho = self._geo["density"]
        if not np.any(rho > 0.0):
            raise ValueError("the vibrations of a shell: the densities of its layers")
        p = np.zeros((*self.volume.shape, 12, 12))
        for tau in range(3):
            p[..., 4 * tau, 4 * tau] = rho * self._weights()
        return self._matrix(self.volume, p)

    def _internal(self, coefficients: np.ndarray, tangent: bool = True):
        """The internal forces and the tangent stiffness in finite rotations."""
        atoms = self._evaluate(self.volume, coefficients)
        _h, m, strain = self._strain_parts(atoms, True)
        stress = np.einsum("pqtij,pqtj->pqti", self._geo["stiffness"], strain)
        lmap, w = self._lmap(), self._weights()
        b = np.einsum("pqtij,pqtjk->pqtik", m, lmap)
        r = np.einsum("pqtji,pqtj->pqti", b, stress) * w[..., None]
        force = self._vector(self.volume, r)
        if not tangent:
            return force, None
        c = self._geo["stiffness"]
        p = np.einsum("pqtji,pqtjk,pqtkl->pqtil", b, c, b, optimize=True) * w[..., None, None]
        p = p + self._point_geometric(stress)
        return force, self._matrix(self.volume, p)

    # -- the supports and the loads ------------------------------------------------------------

    def _boundary(self, where, at=None) -> tuple[_Grid, str]:
        """The grid of a face (``"xi1-"``... ``"top"``), of a line on a face of an edge (at
        ``ξ3 = at``) or of a point (``where``: its parameters), and its kind."""
        if not isinstance(where, str):
            xi = np.asarray(where, dtype=float).reshape(3)
            return self._grid(
                np.array([xi[0]]), np.ones(1), np.array([xi[1]]), np.ones(1), xi[2]
            ), "point"
        if where not in EDGES:
            raise ValueError(
                f"the boundary: one of {', '.join(EDGES)}, or the parameters of a point"
            )
        axis, value = EDGES[where]
        x1, w1 = _rule(self._cuts["xi1"], self.counts[0])
        x2, w2 = _rule(self._cuts["xi2"], self.counts[1])
        if axis == 0:
            x1, w1 = np.array([value]), np.ones(1)
        elif axis == 1:
            x2, w2 = np.array([value]), np.ones(1)
        if axis == 2:
            return self._grid(x1, w1, x2, w2, value), "face"
        if at is not None:
            return self._grid(x1, w1, x2, w2, float(at)), "line"
        return self._grid(x1, w1, x2, w2, None), "face"

    def _measure(self, grid: _Grid, kind: str, where) -> np.ndarray:
        """The area, length or unit weight of the points of a boundary grid."""
        if kind == "point":
            return np.ones(grid.shape)
        jac = self._geometry(grid)["jacobian"]
        g = [jac[..., k] for k in range(3)]
        axis = EDGES[where][0]
        if kind == "line":
            along = 1 - axis
            return grid.weights * np.linalg.norm(g[along], axis=-1)
        others = [k for k in range(3) if k != axis]
        return grid.weights * np.linalg.norm(_cross(g[others[0]], g[others[1]]), axis=-1)

    @staticmethod
    def _components(components) -> tuple[str, list[int]]:
        text = str(components).lower()
        if text in ("all", "xyz"):
            return "cartesian", [0, 1, 2]
        if text and set(text) <= set("xyz"):
            return "cartesian", ["xyz".index(c) for c in text]
        if text and set(text) <= set("123"):
            return "frame", [int(c) - 1 for c in text]
        raise ValueError("components: letters among x, y, z (the axes) or among 1, 2, 3 (the "
                         "frame of the surface: along it, across it, its normal)")  # fmt: skip

    def support(self, where, components="xyz", *, value=None, at=None, penalty=None) -> Shell:
        """Hold the ``components`` (``"xyz"`` and its subsets, or ``"123"`` of the frame of
        the surface) of the displacement on a face of an edge (``"xi1-"``, ``"xi1+"``,
        ``"xi2-"``, ``"xi2+"``; ``"top"`` and ``"bottom"`` for the faces of the shell), on
        its line at ``ξ3 = at`` (a hinge: ``at=0`` on the middle surface), or at a point
        (``where``: its parameters); ``value``: the displacement there per unit load factor
        (Cartesian, or a function of the points), zero by default; ``penalty`` as the
        shell's. Returns the shell."""
        grid, kind = self._boundary(where, at)
        frame_kind, picked = self._components(components)
        geo = self._geometry(grid)
        measure = self._measure(grid, kind, where)
        scale = float(self.penalty if penalty is None else penalty) * self.young
        omega = {"face": scale / self.length, "line": scale, "point": scale * self.length}[kind]
        if frame_kind == "cartesian":
            pick = np.zeros((3, 3))
            pick[picked, picked] = 1.0
            proj = np.broadcast_to(pick, (*grid.shape, 3, 3))
        else:
            e = np.broadcast_to(geo["frame"][:, :, None], (*grid.shape, 3, 3))
            proj = sum(e[..., k, :, None] * e[..., k, None, :] for k in picked)
        frame = np.broadcast_to(geo["frame"][:, :, None], (*grid.shape, 3, 3))  # (τ, vector)
        weight = omega * measure
        p = np.zeros((*grid.shape, 12, 12))
        for tau in range(3):
            for sigma in range(3):
                coupling = np.einsum("...i,...ij,...j->...", frame[..., tau, :], proj,
                                     frame[..., sigma, :])  # fmt: skip
                p[..., 4 * tau, 4 * sigma] = weight * coupling
        matrix = self._matrix(grid, p)
        vector = np.zeros(self.dofs)
        target = None
        if value is not None:
            if callable(value):
                pts = geo["position"]
                target = np.asarray(value(pts[..., 0], pts[..., 1], pts[..., 2]), dtype=float)
            else:
                target = np.asarray(value, dtype=float)
            target = np.broadcast_to(target, (*grid.shape, 3))
            vector = self._vector(grid, self._spring_forces(frame, proj, weight, target))
        self._supports.append({"matrix": matrix, "vector": vector, "grid": grid, "frame": frame,
                               "projector": proj, "weight": weight, "target": target})  # fmt: skip
        return self

    @staticmethod
    def _spring_forces(frame, proj, weight, gap) -> np.ndarray:
        """The atoms of the forces of the springs of a support for the gaps (Cartesian)."""
        pd = np.einsum("...ij,...j->...i", proj, gap)
        r = np.zeros((*gap.shape[:-1], 12))
        for tau in range(3):
            r[..., 4 * tau] = weight * np.einsum("...i,...i->...", frame[..., tau, :], pd)
        return r

    def _support_forces(self, coefficients: np.ndarray, factor: float) -> np.ndarray:
        """The forces of the springs of the supports, ``R x - λ F_d``, from the gaps at
        their points (the displacements less those prescribed): computed so, they keep the
        precision that the product of the stiff matrix ``R`` by the coefficients loses."""
        out = np.zeros(self.dofs)
        for support in self._supports:
            grid, frame = support["grid"], support["frame"]
            atoms = self._evaluate(grid, coefficients)
            gap = sum(atoms[..., 4 * t, None] * frame[..., t, :] for t in range(3))
            if support["target"] is not None:
                gap = gap - factor * support["target"]
            out += self._vector(grid, self._spring_forces(frame, support["projector"],
                                                          support["weight"], gap))  # fmt: skip
        return out

    def load(self, where, force, *, at=None, normal: bool = False) -> Shell:
        """A dead load per unit load factor: a traction (force per unit area) on a face
        (``where``: ``"top"``, ``"bottom"`` or the face of an edge), a force per unit length
        on a line of the face of an edge (at ``ξ3 = at``), a force at a point (``where``:
        its parameters) or per unit volume (``"volume"``: a weight); ``force``: a Cartesian
        vector, a function of the points, or with
        ``normal`` a number, the traction along the normal to the undeformed surface (a
        pressure, positive along ``n̂``). Returns the shell."""
        if isinstance(where, str) and where == "volume":
            grid, kind = self.volume, "volume"
            geo = self._geo
            measure = self._weights()
        else:
            grid, kind = self._boundary(where, at)
            geo = self._geometry(grid)
            measure = self._measure(grid, kind, where)
        if normal:
            vector = float(force) * np.broadcast_to(geo["normal"][:, :, None], (*grid.shape, 3))
        elif callable(force):
            pts = geo["position"]
            vector = np.asarray(force(pts[..., 0], pts[..., 1], pts[..., 2]), dtype=float)
            vector = np.broadcast_to(vector, (*grid.shape, 3))
        else:
            vector = np.broadcast_to(np.asarray(force, dtype=float), (*grid.shape, 3))
        frame = np.broadcast_to(geo["frame"][:, :, None], (*grid.shape, 3, 3))
        r = np.zeros((*grid.shape, 12))
        for tau in range(3):
            r[..., 4 * tau] = measure * np.einsum("...i,...i->...", frame[..., tau, :], vector)
        self._loads.append(self._vector(grid, r))
        return self

    def clear(self) -> Shell:
        """Remove the supports and the loads."""
        self._supports, self._loads = [], []
        return self

    def _penalties(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._supports:
            raise ValueError("the shell: no support (support)")
        matrix = sum(s["matrix"] for s in self._supports)
        vector = sum(s["vector"] for s in self._supports)
        return matrix, vector

    def _reference_loads(self) -> np.ndarray:
        _, prescribed = self._penalties()
        loads = sum(self._loads) if self._loads else np.zeros(self.dofs)
        out = loads + prescribed
        if not np.any(out):
            raise ValueError("the shell: no load (load, or a support with a value)")
        return out

    # -- the analyses -----------------------------------------------------------------------------

    def _solve(self, k: np.ndarray, f: np.ndarray) -> np.ndarray:
        try:
            factor = cho_factor(0.5 * (k + k.T), check_finite=False)
        except LinAlgError as error:
            raise ValueError(
                "the shell: supports that hold it against its rigid motions"
            ) from error
        return cho_solve(factor, f, check_finite=False)

    def static(
        self, *, nonlinear: bool = False, tol: float = 1e-8, iterations: int = 30
    ) -> ShellState:
        """The response to the loads at the factor one: linear, or in finite rotations by
        Newton's method from the linear response (``nonlinear``; for loads beyond limit
        points, :meth:`path`)."""
        r, _ = self._penalties()
        f = self._reference_loads()
        x = self._solve(self.stiffness() + r, f)
        if not nonlinear:
            return ShellState(self, x, 1.0, False)
        x, _count = newton(self._system(), x, 1.0, tol=tol, iterations=iterations)
        if x is None:
            raise ValueError(
                "static: Newton's method did not converge at the factor one (try path)"
            )
        return ShellState(self, x, 1.0, True)

    def geometric(self, state: ShellState) -> np.ndarray:
        """The geometric stiffness of the stresses of a linear state."""
        atoms = self._evaluate(self.volume, state.coefficients)
        _, _, strain = self._strain_parts(atoms, False)
        stress = np.einsum("pqtij,pqtj->pqti", self._geo["stiffness"], strain)
        return self._matrix(self.volume, self._point_geometric(stress))

    def buckling(self, *, modes: int = 4) -> ShellBuckling:
        """The linear buckling under the loads: the lowest ``modes`` factors of ``(K + R + λ
        K_G) φ = 0``, ``K_G`` that of the linear state under the loads."""
        pre = self.static()
        r, _ = self._penalties()
        k = self.stiffness() + r
        g = self.geometric(pre)
        mu, vectors = eigh(-0.5 * (g + g.T), 0.5 * (k + k.T))
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        keep = np.flatnonzero(mu > floor)[::-1][: int(modes)]
        if keep.size == 0:
            raise ValueError("buckling: nothing compresses the shell (no mode buckles)")
        factors = np.full(int(modes), np.nan)
        factors[: keep.size] = 1.0 / mu[keep]
        return ShellBuckling(factors, vectors[:, keep], pre)

    def frequencies(self, *, modes: int = 6) -> ShellBuckling:
        """The lowest ``modes`` natural angular frequencies (in ``factors``) and modes."""
        r, _ = self._penalties()
        k = self.stiffness() + r
        m = self.mass()
        count = min(int(modes), self.dofs)
        values, vectors = eigh(0.5 * (k + k.T), 0.5 * (m + m.T), subset_by_index=(0, count - 1))
        return ShellBuckling(np.sqrt(np.clip(values, 0.0, None)), vectors, None)

    def _system(self) -> Callable:
        r, _ = self._penalties()
        f = self._reference_loads()
        loads = sum(self._loads) if self._loads else np.zeros(self.dofs)

        def system(x, factor):
            force, tangent = self._internal(x)
            residual = force + self._support_forces(x, factor) - factor * loads
            return residual, tangent + r, f

        return system

    def path(self, *, until: float = 1.0, increment: float = 0.05, probes=None,
             stop: Callable | None = None, steps: int = 200, tol: float = 1e-6,
             iterations: int = 12, imperfection=None, max_length: float | None = None,
             growth: float = 2.0) -> ShellPath:  # fmt: skip
        """The path of equilibrium in finite rotations from the unloaded shell, its load
        factor to ``until``, by the arc-length method (``increment``: the factor of the
        first step); ``probes``: ``{name: (ξ1, ξ2, ξ3, component)}``, the Cartesian
        component (``"x"``, ``"y"``, ``"z"`` or 0, 1, 2) of the displacement at a point,
        recorded along the path; ``stop(state)``: stop after the first state where it is
        true; ``imperfection``: initial coefficients of the displacement (such as a
        buckling mode, scaled), the path starting from that displaced state unstressed is
        not modelled: they are added as a small load of the same shape at the start.
        ``max_length`` and ``growth``: the longest step and its largest growth from one step
        to the next (:func:`~morphogen.shells.continuation.arc_length`): shorter steps keep
        a path with snap-backs on its branch."""
        system = self._system()
        x0 = np.zeros(self.dofs)
        if imperfection is not None:
            vector = np.asarray(imperfection, dtype=float).reshape(-1)
            if vector.size != self.dofs:
                raise ValueError("imperfection: one coefficient per unknown")
            base = system
            k = self.stiffness() + self._penalties()[0]
            push = k @ vector

            def system(x, factor, base=base, push=push):  # (a load of the shape, constant)
                rr, kk, qq = base(x, factor)
                return rr - push, kk, qq

        named = {}
        for name, spec in dict(probes or {}).items():
            xi1, xi2, xi3, comp = spec
            comp = "xyz".index(comp) if isinstance(comp, str) else int(comp)
            named[name] = (np.array([[xi1, xi2, xi3]], dtype=float), comp)

        def stopping(x, factor):
            return bool(stop(ShellState(self, x, factor, True))) if stop is not None else False

        result: ContinuationPath = arc_length(system, x0, 0.0, increment=increment, steps=steps,
                                              until=until,
                                              stop=stopping if stop is not None else None,
                                              tol=tol, iterations=iterations, max_length=max_length,
                                              growth=growth)  # fmt: skip
        states = [ShellState(self, x, float(f), True)
                  for x, f in zip(result.states, result.factors, strict=True)]  # fmt: skip
        values = {name: np.array([float(s.displacement(xi)[0, comp]) for s in states])
                  for name, (xi, comp) in named.items()}  # fmt: skip
        return ShellPath(result.factors, states, values, result.iterations, result.reason)

    # -- fields at points --------------------------------------------------------------------------

    def position(self, xi) -> np.ndarray:
        """The points of parameters ``xi`` (``(n, 3)``) in the undeformed shell."""
        out = []
        for grid in self._points_grid(xi):
            out.append(self._geometry(grid)["position"].reshape(3))
        return np.array(out).reshape(-1, 3)

    def displacement(self, coefficients: np.ndarray, xi) -> np.ndarray:
        """The Cartesian displacements of the coefficients at the parameters ``xi``."""
        out = []
        for grid in self._points_grid(xi):
            atoms = self._evaluate(grid, coefficients)[0, 0, 0]
            frame = self._geometry(grid)["frame"][0, 0]
            out.append(sum(atoms[4 * t] * frame[t] for t in range(3)))
        return np.array(out).reshape(-1, 3)

    def stress(self, coefficients, xi, *, nonlinear: bool = False, kind: str = "cauchy",
               axes: str = "global") -> np.ndarray:  # fmt: skip
        """The stresses (Voigt) of the coefficients at the parameters ``xi`` (see
        :meth:`ShellState.stress`)."""
        if kind not in ("cauchy", "pk2") or axes not in ("global", "material"):
            raise ValueError("stress: kind 'cauchy' or 'pk2', axes 'global' or 'material'")
        out = []
        for grid in self._points_grid(xi):
            geo = self._geometry(grid, materials=True)
            lmap = self._gradient_map(geo)[0, 0, 0]
            atoms = self._evaluate(grid, coefficients)[0, 0, 0]
            h = lmap @ atoms
            hm = h.reshape(3, 3)
            e = 0.5 * (hm + hm.T + (hm.T @ hm if nonlinear else 0.0))
            strain = np.array([e[i, j] * (1.0 if i == j else 2.0) for i, j in _PAIRS])
            s = geo["stiffness"][0, 0, 0] @ strain
            tensor = np.zeros((3, 3))
            for row, (i, j) in enumerate(_PAIRS):
                tensor[i, j] = tensor[j, i] = s[row]
            if kind == "cauchy":
                f = np.eye(3) + (hm if nonlinear else 0.0)
                tensor = f @ tensor @ f.T / np.linalg.det(f)
            if axes == "material":
                rotation = self._material_axes(grid, geo)
                tensor = rotation.T @ tensor @ rotation
            out.append([tensor[i, j] for i, j in _PAIRS])
        return np.array(out)

    def _material_axes(self, grid: _Grid, geo: dict) -> np.ndarray:
        """The axes of the material (columns) at the one point of a grid."""
        g1 = geo["jacobian"][0, 0, 0, :, 0]
        g2 = geo["jacobian"][0, 0, 0, :, 1]
        m3 = _cross(g1, g2)
        m3 = m3 / np.linalg.norm(m3)
        m0 = self.reference - (m3 @ self.reference) * m3
        m0 = m0 / np.linalg.norm(m0)
        layer = self.layers[int(grid.layer[0, 0, 0])]
        r = self.surface.points(grid.xi1, grid.xi2).reshape(1, 1, 3)
        theta = float(
            np.radians(self._value(layer.angle, grid.xi1[:, None], grid.xi2[None, :], r)).reshape(
                -1
            )[0]
        )
        m1 = np.cos(theta) * m0 + np.sin(theta) * _cross(m3, m0)
        return np.stack([m1, _cross(m3, m1), m3], axis=1)
