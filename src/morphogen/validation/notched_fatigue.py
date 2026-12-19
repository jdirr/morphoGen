"""Notched fatigue tests against the critical distances of
:mod:`morphogen.homogenization.critical_distance`: the V-notched round bars of two steels of
the benchmark of COST CA23109 (:mod:`morphogen.validation.multiaxial_fatigue`), their
elastic fields solved here, the lengths of the theory found from some of their series and
the lives of the others predicted.

**The specimens** (:data:`SPECIMENS`): round bars with a circumferential V-notch whose
dimensions the record does not give, read from the drawings of the papers (mm): the
outer diameter ``D``, the net diameter at the root ``d``, the opening angle ``2α`` and the
root radius ``ρ`` as measured where the papers measured it.

* 42CrMo4+QT, Santus et al. (2018): ``D = 20``, ``d = 14``, ``2α = 90°``, ``ρ = 0.21``
  (nominal 0.2), axial (their Fig. 4); their blunt notch (``ρ = 1``) is not in the record.
* 42CrMo4+QT, Benedetti et al. (2022): axial ``D = 20``, ``d = 14``, ``2α = 60°``,
  ``ρ = 0.120``; torsional ``D = 30``, ``d = 22.5``, ``2α = 60°``, ``ρ = 0.157`` (nominal
  0.1; their Fig. 10 and text).
* EN-GJS-600-3, Pedranz et al. (2023), ``d = 14``, ``2α = 60°`` unless said (their
  Fig. 3 and Table 2): sharp axial ``D = 20``, ``ρ = 0.30`` (c, fully reversed); sharp
  axial ``2α = 90°``, ``ρ = 0.22`` (i, at ``R = 0.1``: the record keeps both in one
  family, told apart by their ratio as the paper's tables are); sharp torsional
  ``D = 18.6``, ``ρ = 0.23`` (d); sharp multiaxial ``D = 20``, ``ρ = 0.23`` (e); blunt
  axial, torsional and multiaxial, ``ρ = 1``, ``D = 20``, 18.6 and 20 (f, g, h).

The stresses of the record are the nominal ones of the net section: ``σ_n = 4 F / (π d²)``
and ``τ_n = 16 T / (π d³)``. The elastic constants are those of the record's summaries
(:data:`ELASTIC`).

**The fields** (:func:`notch_field`). The bar is axisymmetric and the loads too, a tension
and a torsion: each is a problem of the half meridian section ``z >= 0`` (the plane of the
notch a plane of symmetry: ``u_z = 0`` in tension, ``u_θ = 0`` in torsion), the far end
loaded by the stresses of the unnotched bar ``2 D`` away (uniform, or linear in the radius),
the radial and the circumferential displacements zero on the axis. The displacements
``(u_r, u_z)`` (tension: strains ``ε_rr, ε_zz, ε_θθ = u_r / r, γ_rz``) or ``u_θ``
(torsion: ``γ_rθ = ∂u_θ/∂r - u_θ / r``, ``γ_zθ``) are interpolated on 9-node
quadrilaterals, integrated by Gauss' rule of 3 x 3 points weighted by ``2 π r``. The mesh
(:func:`meridian_mesh`) is a transfinite interpolation of four edges: the surface from the
root (its arc, the flank and the cylinder), its nodes from a fortieth of the root radius
apart, the steps growing by 12 %; the plane of the notch, graded towards the root alike;
the axis and the far end (a node of the surface moved onto each of its turns, the end of
the arc and the mouth of the notch). Its rows lie at the heights of the nodes of the
surface, so that the elements at the root are squares of the first step. The stresses at
the root, in the frame ``x`` radial, ``y`` hoop, ``z`` axial, are those of the Cartesian
frame of the bisector. Along the bisector they are read in the elements of the first row;
the mean over the ball of radius ``R`` about the root is the integral over the meridian (8
x 8 Gauss points per element near the root) of the stresses turned about the axis and
summed over the arc of each circle within the ball, ``|θ| <= arccos((r² + r_0² + z² - R²)
/ (2 r r_0))``.

**The lengths** (:func:`lengths_from_plain`, :func:`lengths_from_notches`). At each life of
a grid spanning the tests of both series, the median S–N curves (fitted with their run-outs,
:func:`~morphogen.homogenization.sn_curves.fit_sn`) give the plain and the notched nominal
strengths, or those of two notches: the inverse search finds the length at which the method
reads the plain strength from the notch (the opening stress ``σ_zz`` in tension, the shear
``τ_θz`` in torsion), or the length and the strength at which the two notches read one
(:func:`~morphogen.homogenization.critical_distance.two_notches`); between the lives of
the grid the lengths are interpolated in ``log``, beyond them held.

**The lives** (:func:`notched_life_ratios`). Each criterion in finite life
(:class:`~morphogen.homogenization.fatigue.FiniteLife`) is calibrated on the plain curves of
tension and torsion, or on the strengths that two notches give; the history of the stress
tensor that the method reads is ``σ_n(t) A + τ_n(t) T``, ``A`` and ``T`` the tensors read
in the fields of a unit nominal tension and torsion of the specimen, and its life ``N``
the fixed point of the criterion's life at the lengths of ``N`` (the lengths of mode I for
both loads, or of each mode for its own load, ``"modes"``), or at the root (``"root"``,
the peak of the elastic stress, no length).

**Verification** (:func:`santus_lengths`). From the fatigue limits of their Table 2 (at
10⁷ cycles, P50: plain 390 and 337 MPa, blunt 163 and 119, sharp 87.5 and 80.5 at ``R =
-1`` and 0.1), the lengths of the line and point methods of Santus et al.'s Table 3 found
again from the fields solved here.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

from morphogen.homogenization.critical_distance import (
    CriticalDistance,
    critical_length,
    inverse_length,
    two_notches,
)
from morphogen.homogenization.fatigue import FiniteLife
from morphogen.homogenization.sn_curves import SNCurve, fit_sn

#: The publications of the notched series
SANTUS_2018 = "10.1016/j.ijfatigue.2018.03.037"
BENEDETTI_2022 = "10.1016/j.ijfatigue.2022.106787"
PEDRANZ_2023 = "10.1016/j.ijfatigue.2023.107824"
#: The sources of the dimensions of the specimens
SOURCES = (
    "C. Santus, D. Taylor, M. Benedetti (2018), Experimental determination and sensitivity "
    "analysis of the fatigue critical distance obtained with rounded V-notched specimens, "
    "Int. J. Fatigue 113, 113-125, doi:10.1016/j.ijfatigue.2018.03.037",
    "M. Benedetti, C. Santus, F. Berto (2022), Inverse determination and probability "
    "distribution of the mode III strain energy density control radius, Int. J. Fatigue 159, "
    "106787, doi:10.1016/j.ijfatigue.2022.106787",
    "M. Pedranz, V. Fontanari, C. Santus, D. Lusuardi, F. Berto, M. Benedetti (2023), A strain "
    "energy density design approach for large cast iron components: from microstructural "
    "analysis to multiaxial fatigue response, Int. J. Fatigue 175, 107824, "
    "doi:10.1016/j.ijfatigue.2023.107824",
)
#: Young's modulus (MPa) and Poisson's ratio of the materials (the summaries of the record)
ELASTIC = {"42CrMo4_QT": (206000.0, 0.33), "GJS600": (174000.0, 0.27)}
#: The criteria judged in finite life (Sines takes a curve of repeated tension, which the
#: calibrations lack)
LIFE_CRITERIA = ("crossland", "dang_van", "findley", "matake")
#: The ways the stress of a test is read: at the root, or at the lengths of mode I for both
#: loads, or of each mode for its own load
READINGS = ("root", "mode I", "modes")


# -- the notched bar --------------------------------------------------------------------------


@dataclass(frozen=True)
class NotchedBar:
    """A round bar with a circumferential V-notch (mm and degrees): its ``outer`` diameter
    ``D``, its ``net`` diameter at the root ``d``, the opening ``angle`` of the notch
    ``2α`` (0 for a U-notch) and its root ``radius`` ``ρ``; ``length`` the half-length
    modelled from the plane of the notch (``2 D`` by default)."""

    outer: float
    net: float
    angle: float
    radius: float
    length: float | None = None

    def __post_init__(self) -> None:
        for name in ("outer", "net", "radius"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"NotchedBar: a positive {name}, got {value!r}")
        if not self.net < self.outer:
            raise ValueError("NotchedBar: a net diameter below the outer one")
        if not 0.0 <= float(self.angle) < 180.0:
            raise ValueError("NotchedBar: an opening angle in [0, 180) degrees")
        if self.length is not None and not float(self.length) > self.depth + self.radius:
            raise ValueError("NotchedBar: a half-length beyond the notch")
        if self._flank_start()[0] > self.outer / 2:
            raise ValueError("NotchedBar: a root radius too large for the depth of the notch")

    @property
    def depth(self) -> float:
        """The depth of the notch, ``(D - d) / 2``."""
        return 0.5 * (self.outer - self.net)

    @property
    def half_length(self) -> float:
        return 2.0 * self.outer if self.length is None else float(self.length)

    def _flank_start(self) -> tuple[float, float]:
        """The point where the root arc meets the flank (r, z)."""
        half = math.radians(0.5 * self.angle)
        reach = 0.5 * math.pi - half  # the angle of the arc from the root to the flank
        centre = 0.5 * self.net + self.radius
        return centre - self.radius * math.cos(reach), self.radius * math.sin(reach)

    def profile(self, s) -> np.ndarray:
        """The points (``n x 2``, ``r`` and ``z``) of the surface at the arc lengths ``s``
        from the root: the arc of the root, the flank, then the cylinder up to the end."""
        s = np.asarray(s, dtype=float)
        half = math.radians(0.5 * self.angle)
        reach = 0.5 * math.pi - half
        centre = 0.5 * self.net + self.radius
        arc = self.radius * reach
        start = np.array(self._flank_start())
        flank = (0.5 * self.outer - start[0]) / math.cos(half)
        mouth = start + flank * np.array([math.cos(half), math.sin(half)])
        out = np.empty((s.size, 2))
        on_arc = s <= arc
        phi = s[on_arc] / self.radius
        out[on_arc] = np.column_stack([centre - self.radius * np.cos(phi),
                                       self.radius * np.sin(phi)])  # fmt: skip
        on_flank = (s > arc) & (s <= arc + flank)
        t = s[on_flank] - arc
        out[on_flank] = start + t[:, None] * np.array([math.cos(half), math.sin(half)])
        beyond = s > arc + flank
        out[beyond] = np.column_stack([np.full(beyond.sum(), 0.5 * self.outer),
                                       mouth[1] + s[beyond] - arc - flank])  # fmt: skip
        return out

    @property
    def corners(self) -> tuple[float, float]:
        """The arc lengths from the root at which the surface turns: the end of the arc and
        the mouth of the notch (the end of the flank)."""
        half = math.radians(0.5 * self.angle)
        start = self._flank_start()
        arc = self.radius * (0.5 * math.pi - half)
        return arc, arc + (0.5 * self.outer - start[0]) / math.cos(half)

    @property
    def perimeter(self) -> float:
        """The length of the surface from the root to the end of the model."""
        half = math.radians(0.5 * self.angle)
        start = self._flank_start()
        flank = (0.5 * self.outer - start[0]) / math.cos(half)
        mouth = start[1] + flank * math.sin(half)
        return self.radius * (0.5 * math.pi - half) + flank + self.half_length - mouth


def _graded(length: float, first: float, growth: float, largest: float) -> np.ndarray:
    """Positions from 0 to ``length``: steps from ``first`` growing by ``growth`` up to
    ``largest``, scaled to end at ``length``."""
    steps, total = [], 0.0
    step = first
    while total + step < length:
        steps.append(step)
        total += step
        step = min(step * growth, largest)
    if steps and length - total < 0.5 * steps[-1]:
        steps[-1] += length - total
    else:
        steps.append(length - total)
    return np.concatenate([[0.0], np.cumsum(steps)]) * (length / sum(steps))


def _with_middles(corners: np.ndarray) -> np.ndarray:
    """The corner positions and the middles between them (2 n + 1)."""
    out = np.empty(2 * corners.size - 1)
    out[0::2] = corners
    out[1::2] = 0.5 * (corners[:-1] + corners[1:])
    return out


@dataclass
class MeridianMesh:
    """A mesh of 9-node quadrilaterals of the half meridian section of a notched bar
    (``z >= 0``): its ``nodes`` (``n x 2``: ``r``, ``z``), its ``elements`` (``m x 9``,
    the corners counterclockwise, the middles of the sides, the centre), and the nodes
    on the ``axis``, on the plane of the notch (``plane``) and on the loaded ``end``."""

    nodes: np.ndarray
    elements: np.ndarray
    axis: np.ndarray
    plane: np.ndarray
    end: np.ndarray
    bar: NotchedBar


def meridian_mesh(bar: NotchedBar, *, first: float | None = None, growth: float = 1.12,
                  columns: int = 48) -> MeridianMesh:  # fmt: skip
    """The mesh of the half meridian section by transfinite interpolation: rows at the
    heights of the nodes of the surface (steps from ``first``, a fortieth of the root
    radius by default, growing by ``growth`` along the surface from the root), columns
    from the axis graded towards the root in the plane of the notch (``columns``
    elements), the width a row gains over the net radius spread evenly over them."""
    first = bar.radius / 40.0 if first is None else float(first)
    net = 0.5 * bar.net
    # the surface, from the root up to the end of the model
    s = _graded(bar.perimeter, first, growth, largest=0.5 * bar.outer / 8)
    for corner in bar.corners:  # a node at each turn of the surface
        nearest = int(np.argmin(np.abs(s[1:-1] - corner))) + 1
        s[nearest] = corner
    surface = bar.profile(_with_middles(s))
    # the plane of the notch, from the axis to the root, graded towards the root
    depth = _graded(net, first, growth, largest=net / max(columns // 3, 1))
    bottom = _with_middles(net - depth[::-1])
    count = bottom.size
    share = np.linspace(0.0, 1.0, count)
    top = _with_middles(np.linspace(0.0, 0.5 * bar.outer, (count - 1) // 2 + 1))
    blend = surface[:, 1:2] / bar.half_length
    radius = surface[:, :1]
    r = (1.0 - blend) * (bottom[None, :] + share[None, :] * (radius - net)) + blend * (
        top[None, :] + share[None, :] * (radius - 0.5 * bar.outer)
    )
    z = np.repeat(surface[:, 1:2], count, axis=1)
    rows = surface.shape[0]
    nodes = np.column_stack([r.ravel(), z.ravel()])
    index = np.arange(rows * count).reshape(rows, count)
    elements = []
    for j in range(0, rows - 1, 2):
        for i in range(0, count - 1, 2):
            elements.append([index[j, i], index[j, i + 2], index[j + 2, i + 2], index[j + 2, i],
                             index[j, i + 1], index[j + 1, i + 2], index[j + 2, i + 1],
                             index[j + 1, i], index[j + 1, i + 1]])  # fmt: skip
    return MeridianMesh(
        nodes=nodes,
        elements=np.asarray(elements, dtype=np.int64),
        axis=index[:, 0].copy(),
        plane=index[0, :].copy(),
        end=index[-1, :].copy(),
        bar=bar,
    )


# -- the elastic fields ---------------------------------------------------------------------


def _shape(xi: np.ndarray, eta: np.ndarray):
    """The 9-node shape functions and their derivatives at points (xi, eta)."""

    def lagrange(t):
        return np.stack([0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0)], axis=-1)

    def slope(t):
        return np.stack([t - 0.5, -2.0 * t, t + 0.5], axis=-1)

    # local node k at (a, b) indices in {0, 1, 2} of xi and eta
    order = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (1, 1)]
    lx, ly, dx, dy = lagrange(xi), lagrange(eta), slope(xi), slope(eta)
    n = np.stack([lx[..., a] * ly[..., b] for a, b in order], axis=-1)
    dn_dxi = np.stack([dx[..., a] * ly[..., b] for a, b in order], axis=-1)
    dn_deta = np.stack([lx[..., a] * dy[..., b] for a, b in order], axis=-1)
    return n, dn_dxi, dn_deta


def _gauss(points: int):
    x, w = np.polynomial.legendre.leggauss(points)
    xi, eta = np.meshgrid(x, x, indexing="ij")
    return xi.ravel(), eta.ravel(), np.outer(w, w).ravel()


def _geometry(mesh: MeridianMesh, xi, eta):
    """Shape functions, their gradients in (r, z), the radius and the Jacobian of each
    element at the points (xi, eta): (m x p x 9), (m x p x 9 x 2), (m x p), (m x p)."""
    n, dxi, deta = _shape(np.asarray(xi), np.asarray(eta))
    coords = mesh.nodes[mesh.elements]  # m x 9 x 2
    # m x p x 2 x 2, the rows the derivatives along xi and eta
    jac = np.stack([np.einsum("pk,mkc->mpc", dxi, coords),
                    np.einsum("pk,mkc->mpc", deta, coords)], axis=-2)  # fmt: skip
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    if not np.all(det > 0):
        raise ValueError("meridian mesh: an element folded over itself")
    inv = (
        np.stack(
            [
                np.stack([jac[..., 1, 1], -jac[..., 0, 1]], -1),
                np.stack([-jac[..., 1, 0], jac[..., 0, 0]], -1),
            ],
            -2,
        )
        / det[..., None, None]
    )
    local = np.stack([np.broadcast_to(dxi, (*det.shape, 9)),
                      np.broadcast_to(deta, (*det.shape, 9))], axis=-1)  # fmt: skip
    grad = np.einsum("mpka,mpca->mpkc", local, inv)  # the derivatives along r and z
    radius = np.einsum("pk,mk->mp", n, coords[..., 0])
    return np.broadcast_to(n, (*det.shape, 9)), grad, radius, det


def _lame(young: float, poisson: float) -> tuple[float, float]:
    return (young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
            young / (2.0 * (1.0 + poisson)))  # fmt: skip


def _strains(kind: str, n, grad, radius) -> np.ndarray:
    """The strain-displacement matrices (... x strains x dofs of the element): for the
    ``"axial"`` problem the strains ``ε_rr, ε_zz, ε_θθ, γ_rz`` of ``(u_r, u_z)``, for the
    ``"torsion"`` the shears ``γ_rθ, γ_zθ`` of ``u_θ``."""
    shape = n.shape[:-1]
    if kind == "axial":
        b = np.zeros((*shape, 4, 18))
        b[..., 0, 0::2] = grad[..., 0]
        b[..., 1, 1::2] = grad[..., 1]
        b[..., 2, 0::2] = n / radius[..., None]
        b[..., 3, 0::2] = grad[..., 1]
        b[..., 3, 1::2] = grad[..., 0]
        return b
    b = np.zeros((*shape, 2, 9))
    b[..., 0, :] = grad[..., 0] - n / radius[..., None]
    b[..., 1, :] = grad[..., 1]
    return b


def _elasticity(kind: str, young: float, poisson: float) -> np.ndarray:
    lam, mu = _lame(young, poisson)
    if kind == "axial":
        d = np.full((3, 3), lam) + 2.0 * mu * np.eye(3)
        out = np.zeros((4, 4))
        out[:3, :3] = d
        out[3, 3] = mu
        return out
    return mu * np.eye(2)


def _end_forces(mesh: MeridianMesh, traction) -> np.ndarray:
    """The nodal forces of a traction ``traction(r)`` over the loaded end (per node of the
    end, in its direction), over the circle of each radius (``2 π r``)."""
    nodes = mesh.end
    r_end = mesh.nodes[nodes, 0]
    out = np.zeros(nodes.size)
    x, w = np.polynomial.legendre.leggauss(4)
    shape = np.stack([0.5 * x * (x - 1.0), 1.0 - x * x, 0.5 * x * (x + 1.0)], axis=-1)
    slope = np.stack([x - 0.5, -2.0 * x, x + 0.5], axis=-1)
    for i in range(0, nodes.size - 1, 2):
        rr = r_end[i : i + 3]
        r = shape @ rr
        jac = slope @ rr
        out[i : i + 3] += (shape * (traction(r) * 2.0 * math.pi * r * jac * w)[:, None]).sum(axis=0)
    return out


@dataclass
class NotchField:
    """The elastic field of a notched bar under a unit nominal stress of its net section:
    an axial stress ``σ_n = 4 F / (π d²)`` (``kind="axial"``) or a torsion ``τ_n = 16 T /
    (π d³)`` (``kind="torsion"``), the bar clamped by its plane of symmetry (the plane of
    the notch): ``displacements`` of the nodes of the ``mesh``, with its ``young`` modulus
    and ``poisson`` ratio."""

    mesh: MeridianMesh
    kind: str
    young: float
    poisson: float
    displacements: np.ndarray
    tables: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)

    def stresses(self, elements, xi, eta) -> np.ndarray:
        """The stresses at the local points ``(xi, eta)`` of ``elements`` (one point each),
        in Voigt components of the frame of the meridian (``x`` radial, ``y`` hoop, ``z``
        axial: ``σ_rr, σ_θθ, σ_zz, τ_θz, τ_rz, τ_rθ``)."""
        elements = np.asarray(elements, dtype=np.int64).reshape(-1)
        xi = np.asarray(xi, dtype=float).reshape(-1)
        eta = np.asarray(eta, dtype=float).reshape(-1)
        n, dxi, deta = _shape(xi, eta)  # p x 9
        coords = self.mesh.nodes[self.mesh.elements[elements]]  # p x 9 x 2
        jac = np.stack([np.einsum("pk,pkc->pc", dxi, coords),
                        np.einsum("pk,pkc->pc", deta, coords)], axis=-2)  # fmt: skip
        inv = np.linalg.inv(jac)
        grad = np.einsum("pka,pca->pkc", np.stack([dxi, deta], -1), inv)
        radius = np.einsum("pk,pk->p", n, coords[..., 0])
        b = _strains(self.kind, n, grad, np.maximum(radius, 1e-300))
        d = _elasticity(self.kind, self.young, self.poisson)
        nodes = self.mesh.elements[elements]
        out = np.zeros((elements.size, 6))
        if self.kind == "axial":
            u = self.displacements.reshape(-1, 2)[nodes].reshape(elements.size, 18)
            s = np.einsum("ij,pjk,pk->pi", d, b, u)  # rr, zz, tt, rz
            out[:, 0], out[:, 1], out[:, 2], out[:, 4] = s[:, 0], s[:, 2], s[:, 1], s[:, 3]
        else:
            u = self.displacements[nodes]
            s = np.einsum("ij,pjk,pk->pi", d, b, u)  # r-theta, z-theta
            out[:, 5], out[:, 3] = s[:, 0], s[:, 1]
        return out

    def bisector(self, depth) -> np.ndarray:
        """The stresses (``n x 6``, as :meth:`stresses`, which at ``θ = 0`` are those of the
        Cartesian frame) at the ``depth`` below the root in the plane of the notch."""
        depth = np.atleast_1d(np.asarray(depth, dtype=float))
        net = 0.5 * self.mesh.bar.net
        r = net - depth
        if np.any(depth < 0) or np.any(r < 0):
            raise ValueError("NotchField: depths between the root and the axis")
        plane = self.mesh.nodes[self.mesh.plane, 0]
        corners = plane[0::2]
        segment = np.clip(np.searchsorted(corners, r, side="right") - 1, 0, corners.size - 2)
        # the elements of the first row, in the order of the plane's segments
        first_row = np.flatnonzero(np.isin(self.mesh.elements[:, 0], self.mesh.plane))
        order = np.argsort(self.mesh.nodes[self.mesh.elements[first_row, 0], 0])
        elements = first_row[order][segment]
        a, b = corners[segment], corners[segment + 1]
        xi = 2.0 * (r - a) / (b - a) - 1.0
        return self.stresses(elements, xi, np.full(xi.shape, -1.0))

    @property
    def peak(self) -> float:
        """The stress concentration factor of the root: the largest principal stress at the
        root (axial) or its shear stress (torsion), over the nominal stress."""
        s = self.bisector(0.0)[0]
        return float(s[2]) if self.kind == "axial" else float(s[3])

    def ball(self, radius: float, *, points: int = 8) -> np.ndarray:
        """The mean of the stress tensor (Voigt, frame of the root) over the part of the ball
        of ``radius`` about the root that the bar holds: the meridian section integrated by
        Gauss' rule of ``points`` x ``points`` per element, each point weighted by the arc
        of its circle about the axis inside the ball (the components turned from the frame
        of the point's meridian to that of the root's)."""
        net = 0.5 * self.mesh.bar.net
        coords = self.mesh.nodes[self.mesh.elements]
        near = np.min(np.hypot(coords[..., 0] - net, coords[..., 1]), axis=1) <= radius + np.max(
            np.ptp(coords, axis=1), axis=1
        )
        elements = np.flatnonzero(near)
        xi, eta, w = _gauss(points)
        count = xi.size
        ids = np.repeat(elements, count)
        xi_all, eta_all = np.tile(xi, elements.size), np.tile(eta, elements.size)
        n, dxi, deta = _shape(xi_all, eta_all)
        c = self.mesh.nodes[self.mesh.elements[ids]]
        r = np.einsum("pk,pk->p", n, c[..., 0])
        z = np.einsum("pk,pk->p", n, c[..., 1])
        jr = np.einsum("pk,pk->p", dxi, c[..., 0]) * np.einsum("pk,pk->p", deta, c[..., 1])
        jr -= np.einsum("pk,pk->p", deta, c[..., 0]) * np.einsum("pk,pk->p", dxi, c[..., 1])
        # half the angle of the circle of radius r at height z within the ball
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine = (r * r + net * net + z * z - radius * radius) / (2.0 * r * net)
        half = np.arccos(np.clip(cosine, -1.0, 1.0))
        weight = np.tile(w, elements.size) * jr * r
        inside = half > 0
        s = self.stresses(ids[inside], xi_all[inside], eta_all[inside])
        h, wt = half[inside], weight[inside]
        cos2 = h + 0.5 * np.sin(2.0 * h)
        sin2 = h - 0.5 * np.sin(2.0 * h)
        mean = np.zeros(6)
        mean[0] = np.sum(wt * (s[:, 0] * cos2 + s[:, 1] * sin2))
        mean[1] = np.sum(wt * (s[:, 0] * sin2 + s[:, 1] * cos2))
        mean[2] = np.sum(wt * s[:, 2] * 2.0 * h)
        mean[3] = np.sum(wt * s[:, 3] * 2.0 * np.sin(h))
        mean[4] = np.sum(wt * s[:, 4] * 2.0 * np.sin(h))
        mean[5] = np.sum(wt * s[:, 5] * np.sin(2.0 * h))
        return mean / np.sum(wt * 2.0 * h)


def notch_field(bar: NotchedBar, kind: str, *, young: float = 200e3, poisson: float = 0.3,
                mesh: MeridianMesh | None = None, **options) -> NotchField:  # fmt: skip
    """The elastic field of the notched ``bar`` under a unit nominal stress of its net
    section, axial or in torsion (``kind``), by quadratic elements of its meridian
    (:func:`meridian_mesh` with ``options``): the bar clamped by the plane of the notch
    (``u_z = 0`` or ``u_θ = 0``, by symmetry), the far end loaded by the stress of the
    unnotched bar (uniform, or linear in the radius)."""
    if kind not in ("axial", "torsion"):
        raise ValueError(f"notch_field: an axial or a torsion load, got {kind!r}")
    mesh = meridian_mesh(bar, **options) if mesh is None else mesh
    xi, eta, w = _gauss(3)
    n, grad, radius, det = _geometry(mesh, xi, eta)
    weight = 2.0 * math.pi * radius * det * w[None, :]
    b = _strains(kind, n, grad, radius)
    d = _elasticity(kind, young, poisson)
    local = np.einsum("mpik,ij,mpjl,mp->mkl", b, d, b, weight)
    per = 2 if kind == "axial" else 1
    dofs = (mesh.elements[:, :, None] * per + np.arange(per)[None, None, :]).reshape(
        len(mesh.elements), -1
    )
    rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
    cols = np.tile(dofs, (1, dofs.shape[1])).ravel()
    size = per * len(mesh.nodes)
    stiffness = sparse.csr_matrix((local.ravel(), (rows, cols)), shape=(size, size))
    force = np.zeros(size)
    outer, net = 0.5 * bar.outer, 0.5 * bar.net
    if kind == "axial":
        force[per * mesh.end + 1] = _end_forces(mesh, lambda r: np.full_like(r, (net / outer) ** 2))
        fixed = np.concatenate([per * mesh.plane + 1, per * mesh.axis])
    else:
        torque = math.pi * bar.net**3 / 16.0
        polar = math.pi * bar.outer**4 / 32.0
        force[mesh.end] = _end_forces(mesh, lambda r: torque * r / polar)
        fixed = np.concatenate([mesh.plane, mesh.axis])
    free = np.setdiff1d(np.arange(size), fixed)
    u = np.zeros(size)
    u[free] = sparse_linalg.spsolve(stiffness[free][:, free].tocsc(), force[free])
    return NotchField(mesh=mesh, kind=kind, young=float(young), poisson=float(poisson),
                      displacements=u)  # fmt: skip


# -- the specimens -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Specimen:
    """The notched bar of the tests of a ``family`` of the record, for a ``material`` in the
    publication of its ``reference``: its ``bar``, the axial load ``ratio`` of its tests
    where a family holds two geometries told apart by it, and the ``label`` of its drawing."""

    material: str
    reference: str
    family: str
    bar: NotchedBar
    ratio: float | None = None
    label: str = ""


SPECIMENS = (
    Specimen("42CrMo4_QT", SANTUS_2018, "Sharp_axial", NotchedBar(20.0, 14.0, 90.0, 0.21),
             label="Santus et al. 2018, Fig. 4"),
    Specimen("42CrMo4_QT", BENEDETTI_2022, "Sharp_axial", NotchedBar(20.0, 14.0, 60.0, 0.120),
             label="Benedetti et al. 2022, Fig. 10 (b)"),
    Specimen("42CrMo4_QT", BENEDETTI_2022, "Sharp_torsion",
             NotchedBar(30.0, 22.5, 60.0, 0.157), label="Benedetti et al. 2022, Fig. 10 (d)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_axial", NotchedBar(20.0, 14.0, 60.0, 0.30),
             ratio=-1.0, label="Pedranz et al. 2023, Fig. 3 (c)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_axial", NotchedBar(20.0, 14.0, 90.0, 0.22),
             ratio=0.1, label="Pedranz et al. 2023, Fig. 3 (i)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_torsion", NotchedBar(18.6, 14.0, 60.0, 0.23),
             label="Pedranz et al. 2023, Fig. 3 (d)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_multi", NotchedBar(20.0, 14.0, 60.0, 0.23),
             label="Pedranz et al. 2023, Fig. 3 (e)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_axial", NotchedBar(20.0, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (f)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_torsion", NotchedBar(18.6, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (g)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_multi", NotchedBar(20.0, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (h)"),
)  # fmt: skip


def _ratio(wave) -> float:
    low, high = wave.mean - wave.amplitude, wave.mean + wave.amplitude
    return low / high if high != 0.0 else -math.inf


def specimen_of(test) -> Specimen | None:
    """The specimen of a notched test of the record (:data:`SPECIMENS`), or None."""
    for spec in SPECIMENS:
        if (test.material == spec.material and test.reference.strip().startswith(spec.reference)
                and test.family == spec.family):  # fmt: skip
            if spec.ratio is None or abs(_ratio(test.axial) - spec.ratio) < 0.05:
                return spec
    return None


@functools.lru_cache(maxsize=64)
def specimen_fields(bar: NotchedBar, young: float, poisson: float) -> dict:
    """The fields of a unit nominal tension and torsion of ``bar`` (:func:`notch_field`, on one
    mesh), kept once solved."""
    mesh = meridian_mesh(bar)
    return {kind: notch_field(bar, kind, young=young, poisson=poisson, mesh=mesh)
            for kind in ("axial", "torsion")}  # fmt: skip


def read(field: NotchField, distance: CriticalDistance | None) -> np.ndarray:
    """The stress tensor (Voigt, the frame of the root) that a method reads in ``field``: at
    the root without a ``distance``, at ``L/2`` along the bisector, its mean over ``2L``
    along it, or over the ball of radius ``1.54 L`` that the bar holds."""
    if distance is None:
        return field.bisector(0.0)[0]
    if distance.method == "volume":
        return field.ball(distance.reach)
    return distance.along(lambda points: field.bisector(points[:, 0]), [0.0, 0.0, 0.0],
                          [1.0, 0.0, 0.0], samples=48)  # fmt: skip


# -- the lengths -------------------------------------------------------------------------------


@dataclass
class Lengths:
    """The critical distances of a material in finite life: at the ``lives`` of a grid, the
    ``lengths`` that the ``method`` finds and the ``strength`` it reads there (that of the
    plain curve, or the intrinsic one of two notches), for the load ``kind``."""

    lives: np.ndarray
    lengths: np.ndarray
    strength: np.ndarray
    method: str
    kind: str

    def __call__(self, cycles) -> np.ndarray:
        """The lengths at ``cycles``: interpolated in ``log`` between the lives of the grid,
        held beyond them."""
        logs = np.log10(np.clip(np.asarray(cycles, dtype=float), self.lives[0], self.lives[-1]))
        return 10.0 ** np.interp(logs, np.log10(self.lives), np.log10(self.lengths))

    def distance(self, cycles: float) -> CriticalDistance:
        return CriticalDistance(float(self(cycles)), self.method)

    def curve(self) -> SNCurve:
        """Basquin's line through the strengths read (least squares on their logarithms),
        given at the reference life of 2 × 10⁶ cycles."""
        slope, intercept = np.polyfit(np.log10(self.strength), np.log10(self.lives), 1)
        log_c, m = intercept, -slope
        return SNCurve(strength=float(10.0 ** ((log_c - math.log10(2e6)) / m)), slope=float(m))


def _component(kind: str) -> int:
    """The Voigt component read in the inverse searches: the opening stress ``σ_zz`` in
    tension, the shear ``τ_θz`` in torsion."""
    return 2 if kind == "axial" else 3


def lengths_from_plain(plain: SNCurve, notched: SNCurve, field: NotchField, lives, *,
                       method: str = "point") -> Lengths:  # fmt: skip
    """The lengths at which ``method`` reads the plain strength ``plain(N)`` in ``field`` (a
    unit nominal load of the notch) under the notched strength ``notched(N)``, at ``lives``."""
    lives = np.asarray(lives, dtype=float)
    index = _component(field.kind)
    lengths = np.array([
        inverse_length(lambda length, n=n: float(notched.stress(n)) * read(
            field, CriticalDistance(length, method))[index], float(plain.stress(n)),
            lower=1e-3, upper=1.0)
        for n in lives
    ])  # fmt: skip
    strength = np.array([float(plain.stress(n)) for n in lives])
    return Lengths(lives, lengths, strength, method, field.kind)


def lengths_from_notches(sharp: SNCurve, blunt: SNCurve, sharp_field: NotchField,
                         blunt_field: NotchField, lives, *,
                         method: str = "point") -> Lengths:  # fmt: skip
    """The lengths and the strengths at which ``method`` reads one stress in the fields of a
    sharp and a blunt notch, each under its nominal strength at ``lives``."""
    lives = np.asarray(lives, dtype=float)
    index = _component(sharp_field.kind)
    found = [
        two_notches(
            lambda length, n=n: float(sharp.stress(n)) * read(
                sharp_field, CriticalDistance(length, method))[index],
            lambda length, n=n: float(blunt.stress(n)) * read(
                blunt_field, CriticalDistance(length, method))[index],
            lower=1e-3, upper=1.0)
        for n in lives
    ]  # fmt: skip
    lengths, strength = (np.array(values) for values in zip(*found, strict=True))
    return Lengths(lives, lengths, strength, method, sharp_field.kind)


# -- the calibrations --------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    """How the lengths and the curves of a series are found: the families of its fully
    reversed tests in tension (``axial``) and in torsion, a plain one and a notched one, or
    two notches (``notches``: the sharp then the blunt)."""

    material: str
    reference: str
    axial: tuple[str, str]
    torsion: tuple[str, str] | None
    notches: bool = False


CALIBRATIONS = (
    Calibration("42CrMo4_QT", SANTUS_2018, ("Plain_axial", "Sharp_axial"), None),
    Calibration("42CrMo4_QT", BENEDETTI_2022, ("Plain_axial", "Sharp_axial"),
                ("Plain_torsion", "Sharp_torsion")),
    Calibration("GJS600", PEDRANZ_2023, ("Sharp_axial", "Blunt_axial"),
                ("Sharp_torsion", "Blunt_torsion"), notches=True),
)  # fmt: skip


def _fully_reversed(tests, family: str, kind: str) -> list:
    out = []
    for test in tests:
        if test.family != family or not test.fully_reversed():
            continue
        axial, shear = test.amplitudes
        if (kind == "axial" and axial > 0 and shear == 0) or (kind == "torsion" and shear > 0
                                                              and axial == 0):  # fmt: skip
            out.append(test)
    return out


def _median(tests, kind: str, draws: int) -> SNCurve:
    stress = [t.amplitudes[0] if kind == "axial" else t.amplitudes[1] for t in tests]
    fit = fit_sn(stress, [t.cycles for t in tests], [t.runout for t in tests], draws=draws)
    return fit.median


def _span(*groups) -> tuple[float, float]:
    """The lives that the failures of every group reach: from the largest of their shortest
    to the smallest of their longest."""
    low = max(min(t.cycles for t in g if not t.runout) for g in groups)
    high = min(max(t.cycles for t in g if not t.runout) for g in groups)
    return (low, high) if low < high else (high, low)


@dataclass
class Series:
    """A calibrated series: its ``calibration``, the ``lengths`` of each load (``"axial"``,
    ``"torsion"``), the curves the criteria take (``bending``, ``torsion``: plain or
    intrinsic), the tests that gave the lengths of each load (``used``, by load) and those
    that gave the curves (``curves_used``)."""

    calibration: Calibration
    lengths: dict
    bending: SNCurve | None
    torsion: SNCurve | None
    used: dict
    curves_used: list

    def calibrated(self, test, reading: str) -> bool:
        """Whether ``test`` gave what the ``reading`` takes: the curves, and the lengths of
        mode I (``"mode I"``) or of both modes (``"modes"``)."""
        if test in self.curves_used:
            return True
        if reading == "root":
            return False
        loads = ("axial",) if reading == "mode I" else ("axial", "torsion")
        return any(test in self.used.get(load, ()) for load in loads)


def calibrate(tests, calibration: Calibration, *, method: str = "point", draws: int = 2000,
              grid: int = 13) -> Series:  # fmt: skip
    """The lengths of a series (:data:`CALIBRATIONS`) on a grid of ``grid`` lives over those
    its tests reach, and the curves of its criteria."""
    members = [t for t in tests if t.material == calibration.material
               and t.reference.strip().startswith(calibration.reference)]  # fmt: skip
    young, poisson = ELASTIC[calibration.material]
    lengths, curves, used, curves_used = {}, {}, {}, []
    for kind, pair in (("axial", calibration.axial), ("torsion", calibration.torsion)):
        if pair is None:
            continue
        first, second = (_fully_reversed(members, family, kind) for family in pair)
        if len(first) < 3 or len(second) < 3:
            raise ValueError(f"{calibration.material}: three tests at least in {pair}")
        used[kind] = first + second
        curves_used += first + second if calibration.notches else first
        low, high = _span(first, second)
        lives = np.logspace(math.log10(low), math.log10(high), grid)
        upper, lower = _median(first, kind, draws), _median(second, kind, draws)
        if calibration.notches:
            sharp_spec, blunt_spec = (specimen_of(group[0]) for group in (first, second))
            sharp_field = specimen_fields(sharp_spec.bar, young, poisson)[kind]
            blunt_field = specimen_fields(blunt_spec.bar, young, poisson)[kind]
            lengths[kind] = lengths_from_notches(upper, lower, sharp_field, blunt_field, lives,
                                                 method=method)  # fmt: skip
            curves[kind] = lengths[kind].curve()
        else:
            notch = specimen_fields(specimen_of(second[0]).bar, young, poisson)[kind]
            lengths[kind] = lengths_from_plain(upper, lower, notch, lives, method=method)
            curves[kind] = upper
    return Series(calibration, lengths, curves.get("axial"), curves.get("torsion"), used,
                  curves_used)  # fmt: skip


# -- the lives ---------------------------------------------------------------------------------

#: The lengths (mm) of the tables from which the tensors read at a length are interpolated
_LENGTHS = np.logspace(-3.5, 0.5, 161)


def reader(field: NotchField, method: str):
    """The tensors that ``method`` reads in ``field`` as a function of the length (tests x 6
    for an array of lengths): interpolated in ``log L`` in a table of :data:`_LENGTHS`, kept
    with the field once made."""
    if method not in field.tables:
        field.tables[method] = np.array(
            [read(field, CriticalDistance(length, method)) for length in _LENGTHS]
        )
    table = field.tables[method]
    logs = np.log10(_LENGTHS)

    def at(lengths) -> np.ndarray:
        where = np.log10(np.clip(np.asarray(lengths, dtype=float), _LENGTHS[0], _LENGTHS[-1]))
        return np.stack([np.interp(where, logs, table[:, c]) for c in range(6)], axis=-1)

    return at


def _local(history: np.ndarray, axial: np.ndarray, torsion: np.ndarray) -> np.ndarray:
    """The stresses read (steps x tests x 6) from the nominal histories (steps x tests x 6:
    ``σ_x`` the axial stress, ``τ_xy`` the shear) and the tensors read under unit nominal
    loads (tests x 6)."""
    return history[..., 0:1] * axial[None] + history[..., 5:6] * torsion[None]


def _fixed_point(law: FiniteLife, history: np.ndarray, tensors, iterations: int = 40):
    """The lives of the tests (``history``: steps x tests x 6) whose stresses are read at the
    lengths of their lives (``tensors(lives)``: the tensors read under a unit tension and a
    unit torsion): the fixed point of the criterion's life, from its design life."""
    lives = np.full(history.shape[1], law.design)
    for _ in range(iterations):
        found = law.life(_local(history, *tensors(lives)))
        same = (np.isfinite(found) == np.isfinite(lives)) & np.isclose(
            np.log10(np.where(np.isfinite(found), found, 1.0)),
            np.log10(np.where(np.isfinite(lives), lives, 1.0)),
            rtol=0.0,
            atol=1e-6,
        )
        lives = found
        if same.all():
            break
    return lives


def notched_life_ratios(tests, criteria=LIFE_CRITERIA, *, method: str = "point",
                        steps: int = 72, draws: int = 2000) -> list[dict]:  # fmt: skip
    """The predicted and measured lives of the notched tests of the series of
    :data:`CALIBRATIONS` that have the curves of both loads: for each criterion and each
    way of reading (:data:`READINGS`), rows of the ``material``, ``reference``, ``family``,
    ``specimen``, ``kind``, measured life (``cycles``, ``runout``), ``criterion``,
    ``reading``, ``predicted`` life, its ``ratio`` to the measured one, and whether the
    test gave the lengths or the curves (``calibrated``; at the root, the curves only)."""
    rows = []
    for calibration in CALIBRATIONS:
        members = [t for t in tests if t.notched and t.material == calibration.material
                   and t.reference.strip().startswith(calibration.reference)
                   and specimen_of(t) is not None]  # fmt: skip
        if calibration.torsion is None or not members:
            continue
        series = calibrate(tests, calibration, method=method, draws=draws)
        young, poisson = ELASTIC[calibration.material]
        lives = np.array([t.cycles for t in members])
        lowest, highest = 0.1 * lives.min(), 100.0 * lives.max()
        # the tests by the length of their histories (one frequency or several)
        groups: dict[int, list] = {}
        for test in members:
            groups.setdefault(test.history(steps).shape[0], []).append(test)
        for name in criteria:
            try:
                law = FiniteLife(name, bending=series.bending, torsion=series.torsion,
                                 lowest=lowest, highest=highest)  # fmt: skip
            except ValueError as exc:
                rows += [_row(test, series, name, reading, math.nan, str(exc))
                         for test in members for reading in READINGS]  # fmt: skip
                continue
            for reading in READINGS:
                if reading == "modes" and "torsion" not in series.lengths:
                    continue
                for group in groups.values():
                    rows += _judge(law, series, group, reading, method, steps, young, poisson)
    return rows


def _judge(law, series, tests, reading, method, steps, young, poisson) -> list[dict]:
    """The rows of a group of tests of one length of history, judged by ``law``."""
    history = np.stack([t.history(steps) for t in tests], axis=1)
    fields = [specimen_fields(specimen_of(t).bar, young, poisson) for t in tests]
    if reading == "root":
        axial = np.stack([read(f["axial"], None) for f in fields])
        torsion = np.stack([read(f["torsion"], None) for f in fields])
        predicted = law.life(_local(history, axial, torsion))
    else:
        axial_readers = [reader(f["axial"], method) for f in fields]
        torsion_readers = [reader(f["torsion"], method) for f in fields]
        first = series.lengths["axial"]
        second = first if reading == "mode I" else series.lengths["torsion"]

        def tensors(lives):
            at = np.where(np.isfinite(lives), lives, law.highest)
            axial = np.stack([r(first(n)) for r, n in zip(axial_readers, at, strict=True)])
            torsion = np.stack([r(second(n)) for r, n in zip(torsion_readers, at, strict=True)])
            return axial, torsion

        predicted = _fixed_point(law, history, tensors)
    rows = []
    for test, life in zip(tests, predicted, strict=True):
        reason = None
        if np.isnan(life):
            reason = "beyond the lives where the criterion has a meaning"
        elif np.isinf(life):
            reason = "longer than the longest life searched"
        elif life <= law.lowest * (1.0 + 1e-9):
            reason, life = "shorter than the shortest life searched", math.nan
        rows.append(_row(test, series, law.criterion, reading, float(life), reason))
    return rows


def _row(test, series: Series, criterion, reading, predicted, reason) -> dict:
    calibration = series.calibration
    row = {
        "material": calibration.material, "reference": calibration.reference,
        "family": test.family, "specimen": test.specimen, "kind": test.kind,
        "cycles": test.cycles, "runout": test.runout, "criterion": criterion,
        "reading": reading, "predicted": predicted,
        "ratio": predicted / test.cycles if np.isfinite(predicted) else math.nan,
        "calibrated": series.calibrated(test, reading or "root"),
    }  # fmt: skip
    if reason is not None:
        row["reason"] = reason
    return row


# -- the lengths of Santus et al. (2018) ---------------------------------------------------------

#: The fatigue limits of 42CrMo4+QT at 10⁷ cycles (P50, stress amplitudes, MPa) of Santus et
#: al. (2018, Table 2), by load ratio
SANTUS_LIMITS = {-1.0: {"plain": 390.0, "blunt": 163.0, "sharp": 87.5},
                 0.1: {"plain": 337.0, "blunt": 119.0, "sharp": 80.5}}  # fmt: skip
#: The thresholds of long cracks they measured (MPa √m, ranges), by load ratio
SANTUS_THRESHOLDS = {-1.0: 9.1, 0.1: 7.2}
#: The lengths of their line and point methods (mm, Table 3), by load ratio and notch
SANTUS_LENGTHS = {(-1.0, "sharp"): (0.0273, 0.0505), (-1.0, "blunt"): (0.0970, 0.1836),
                  (0.1, "sharp"): (0.0367, 0.0671), (0.1, "blunt"): (0.0078, 0.0063)}  # fmt: skip
#: Their notched bars: 90°, the sharp notch's radius as measured
SANTUS_BARS = {"sharp": NotchedBar(20.0, 14.0, 90.0, 0.21),
               "blunt": NotchedBar(20.0, 14.0, 90.0, 1.0)}  # fmt: skip


def santus_lengths(methods=("line", "point", "volume")) -> list[dict]:
    """The lengths found by the inverse search from the fatigue limits of Santus et al.
    (:data:`SANTUS_LIMITS`) in the fields of their bars, beside theirs and El Haddad's
    length of the threshold: rows of the load ``ratio``, the ``notch``, its stress
    concentration factor ``kt``, the ``method``, the ``length`` found (mm), the
    ``published`` one (line and point) and ``threshold`` (El Haddad's)."""
    young, poisson = ELASTIC["42CrMo4_QT"]
    rows = []
    for ratio, limits in SANTUS_LIMITS.items():
        threshold = 1e3 * critical_length(SANTUS_THRESHOLDS[ratio], 2.0 * limits["plain"])
        for notch, bar in SANTUS_BARS.items():
            field = specimen_fields(bar, young, poisson)["axial"]
            for method in methods:
                length = inverse_length(
                    lambda length, m=method, f=field, s=limits[notch]: s * read(
                        f, CriticalDistance(length, m))[2],
                    limits["plain"], lower=1e-3, upper=1.0)  # fmt: skip
                published = dict(zip(("line", "point"), SANTUS_LENGTHS[(ratio, notch)],
                                     strict=True)).get(method, math.nan)  # fmt: skip
                rows.append({"ratio": ratio, "notch": notch, "kt": field.peak, "method": method,
                             "length": length, "published": published,
                             "threshold": threshold})  # fmt: skip
    return rows


__all__ = [
    "BENEDETTI_2022",
    "CALIBRATIONS",
    "ELASTIC",
    "LIFE_CRITERIA",
    "PEDRANZ_2023",
    "READINGS",
    "SANTUS_2018",
    "SANTUS_BARS",
    "SANTUS_LENGTHS",
    "SANTUS_LIMITS",
    "SANTUS_THRESHOLDS",
    "SOURCES",
    "SPECIMENS",
    "Calibration",
    "Lengths",
    "MeridianMesh",
    "NotchField",
    "NotchedBar",
    "Series",
    "Specimen",
    "calibrate",
    "lengths_from_notches",
    "lengths_from_plain",
    "meridian_mesh",
    "notch_field",
    "notched_life_ratios",
    "read",
    "santus_lengths",
    "specimen_fields",
    "specimen_of",
]
