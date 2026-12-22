"""Pre-cracked media: networks of flat cracks in a matrix, as in rocks, concretes and ceramics,
their crack density, the intersections and clusters of the cracks, their percolation, and the
effective elastic moduli of the cracked solid.

A crack is a flat convex body of small aperture: an oblate spheroid (the penny-shaped crack of
Eshelby and of Budiansky & O'Connell; elliptic for an ``elongation`` below 1), a flat cylinder
(a ``disc``) or a flat prism on a regular ``polygon`` (the polygonal fractures of the discrete
fracture networks of rock mechanics), of a diameter ``2a`` of any law (a truncated power law,
``{type: power_law, ...}``, for the fractures of rocks over decades of sizes), of an aperture
``2c = aspect_ratio · 2a``, its normal of a law of axes (isotropic, the Fisher law of a set of
joints about its pole, ``{type: von_mises_fisher, kappa: ..., axis: ...}``, or a mixture of
several sets) and turned at random about it. The cracks are placed as a Poisson process of
their centres, free to intersect (``poisson``), or by random sequential addition, no two
closer than ``gap`` (``separated``).

Measures of a crack of area ``A`` and perimeter ``P`` (of its midplane): the crack density of
Budiansky & O'Connell (1976) ``ε = (2 / π V) Σ A² / P`` (``N ⟨a³⟩ / V`` for circular cracks);
the area of the cracks per unit volume ``P32 = Σ A / V`` (one face), their porosity ``Σ v /
V``. The excluded volume of two flat convex cracks of normals at the angle ``γ``, turned at
random in their planes, is ``V_ex = sin γ (A₁ P₂ + A₂ P₁) / π`` (``4π a³ sin γ`` for two discs
of radius ``a``; ``π² a³`` on average over isotropic normals, Charlaix 1984), so that a crack
of a Poisson network meets on average ``ρ' = n (2 ⟨sin γ⟩ / π) E[A] E[P]`` others (``n`` the
number of cracks per unit volume): the percolation parameter, near 2.3 at the threshold of
percolation of random convex cracks whatever their shape (Huseby, Thovert & Adler 1997).

Effective moduli of a matrix of Young's modulus ``E₀`` and Poisson's ratio ``ν₀`` with dry
circular cracks of radii ``a`` (the cracks of other shapes counted as circular cracks of the
same ``A² / P``), in the approximation of non-interacting cracks (Kachanov 1992): the extra
compliance ``ΔS_ijkl = h [(δ_ik α_jl + δ_il α_jk + δ_jk α_il + δ_jl α_ik) / 4 - (ν₀ / 2) β_ijkl]``
with ``h = 32 (1 - ν₀²) / (3 (2 - ν₀) E₀)`` and the crack density tensors ``α = (1/V) Σ a³ n
⊗ n``, ``β = (1/V) Σ a³ n ⊗ n ⊗ n ⊗ n``; for isotropic normals ``E₀ / E = 1 + 16 (1 - ν₀²)
(10 - 3ν₀) ε / (45 (2 - ν₀))``, ``G₀ / G = 1 + 32 (1 - ν₀) (5 - ν₀) ε / (45 (2 - ν₀))``, ``K₀ /
K = 1 + 16 (1 - ν₀²) ε / (9 (1 - 2ν₀))``; for parallel cracks ``E₀ / E_n = 1 + 16 (1 - ν₀²) ε
/ 3`` across them. The self-consistent scheme of Budiansky & O'Connell (1976): the Poisson's
ratio ``ν̄`` of the cracked solid solves ``ε = 45 (ν₀ - ν̄) (2 - ν̄) / (16 (1 - ν̄²) (10ν₀ -
3ν₀ν̄ - ν̄))``, then ``Ē / E₀ = 1 - 16 (1 - ν̄²) (10 - 3ν̄) ε / (45 (2 - ν̄))``, ``Ḡ / G₀ = 1 -
32 (1 - ν̄) (5 - ν̄) ε / (45 (2 - ν̄))``, ``K̄ / K₀ = 1 - 16 (1 - ν̄²) ε / (9 (1 - 2ν̄))``, all
vanishing at ``ε = 9/16``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain
from morphogen.kernels import convex as K
from morphogen.models.base import Model, param, register, register_kind
from morphogen.models.particles import (
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    axes_from_directions,
    random_addition,
)
from morphogen.orientations import Isotropic, OrientationDistribution
from morphogen.seeding import SeedLike, make_rng

CRACK_SHAPES = ("spheroid", "disc", "polygon")
CRACK_PLACEMENTS = ("poisson", "separated")


# -- measures -----------------------------------------------------------------------------------


def ellipse_perimeter(a, b) -> np.ndarray:
    """The perimeter of ellipses of semi-axes ``a, b`` (Ramanujan's second formula, within
    a few 1e-5 of the exact one up to ``b / a = 0.05``)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))


def polygon_prism(sides: int) -> np.ndarray:
    """The vertices of the flat prism on the regular polygon of ``sides`` inscribed in the
    unit circle, of half thickness 1."""
    t = 2.0 * math.pi * np.arange(int(sides)) / int(sides)
    ring = np.stack([np.cos(t), np.sin(t)], axis=1)
    return np.concatenate([np.c_[ring, np.ones(len(t))], np.c_[ring, -np.ones(len(t))]])


def polygon_measures(sides: int, elongation: float) -> tuple[float, float]:
    """The area and perimeter of the regular polygon of ``sides`` inscribed in the unit circle,
    stretched by ``elongation`` across its first axis."""
    t = 2.0 * math.pi * np.arange(int(sides)) / int(sides)
    x, y = np.cos(t), float(elongation) * np.sin(t)
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    perimeter = float(np.sum(np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)))
    return area, perimeter


def unit_measures(shape: str, elongation: float, sides: int) -> tuple[float, float]:
    """The area and perimeter of a crack of major semi-axis 1."""
    if shape == "polygon":
        return polygon_measures(sides, elongation)
    b = 1.0 if shape == "disc" else float(elongation)
    return math.pi * b, float(ellipse_perimeter(1.0, b))


def unit_volume(shape: str, elongation: float, sides: int, aspect: float) -> float:
    """The volume of a crack of major semi-axis 1 and half aperture ``aspect``."""
    if shape == "spheroid":
        return 4.0 * math.pi * elongation * aspect / 3.0
    return 2.0 * aspect * unit_measures(shape, elongation, sides)[0]


def crack_density_tensors(normals, weights) -> tuple[np.ndarray, np.ndarray]:
    """``α = Σ w n ⊗ n`` and ``β = Σ w n ⊗ n ⊗ n ⊗ n``: the crack density tensors of cracks of
    normals ``n`` and weights ``w = a³ / V``."""
    n = np.asarray(normals, dtype=float).reshape(-1, 3)
    w = np.asarray(weights, dtype=float).reshape(-1)
    alpha = np.einsum("k,ki,kj->ij", w, n, n)
    beta = np.einsum("k,ki,kj,kl,km->ijlm", w, n, n, n, n)
    return alpha, beta


def nia_compliance(alpha, beta, poisson_ratio: float) -> np.ndarray:
    """The compliance ``S_ijkl`` of an isotropic matrix of Young's modulus 1 and Poisson's
    ratio ``ν₀`` with dry circular cracks of crack density tensors ``α, β``, in the
    approximation of non-interacting cracks (Kachanov 1992; see the module)."""
    nu = float(poisson_ratio)
    eye = np.eye(3)
    s0 = 0.5 * (1.0 + nu) * (
        np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    ) - nu * np.einsum("ij,kl->ijkl", eye, eye)
    a = np.asarray(alpha, dtype=float)
    sym = 0.25 * (
        np.einsum("ik,jl->ijkl", eye, a)
        + np.einsum("il,jk->ijkl", eye, a)
        + np.einsum("jk,il->ijkl", eye, a)
        + np.einsum("jl,ik->ijkl", eye, a)
    )
    h = 32.0 * (1.0 - nu * nu) / (3.0 * (2.0 - nu))
    return s0 + h * (sym - 0.5 * nu * np.asarray(beta, dtype=float))


def compliance_moduli(s) -> dict[str, float]:
    """The Young's moduli along the axes, the shear moduli in their planes and the bulk
    modulus (Reuss) of a compliance ``S_ijkl``."""
    s = np.asarray(s, dtype=float)
    return {
        "young_x": 1.0 / float(s[0, 0, 0, 0]),
        "young_y": 1.0 / float(s[1, 1, 1, 1]),
        "young_z": 1.0 / float(s[2, 2, 2, 2]),
        "shear_yz": 1.0 / (4.0 * float(s[1, 2, 1, 2])),
        "shear_xz": 1.0 / (4.0 * float(s[0, 2, 0, 2])),
        "shear_xy": 1.0 / (4.0 * float(s[0, 1, 0, 1])),
        "bulk": 1.0 / float(np.einsum("iijj->", s)),
    }


def isotropic_nia(eps: float, nu0: float) -> dict[str, float]:
    """The moduli of a solid with isotropic dry circular cracks of density ``ε`` over those of
    the matrix, in the approximation of non-interacting cracks (see the module)."""
    young = 1.0 / (1.0 + 16.0 * (1.0 - nu0**2) * (10.0 - 3.0 * nu0) * eps / (45.0 * (2.0 - nu0)))
    shear = 1.0 / (1.0 + 32.0 * (1.0 - nu0) * (5.0 - nu0) * eps / (45.0 * (2.0 - nu0)))
    bulk = 1.0 / (1.0 + 16.0 * (1.0 - nu0**2) * eps / (9.0 * (1.0 - 2.0 * nu0)))
    return {"young": young, "shear": shear, "bulk": bulk}


def self_consistent(eps: float, nu0: float) -> dict[str, float]:
    """The moduli of a solid with isotropic dry circular cracks of density ``ε`` over those of
    the matrix, and its Poisson's ratio, in the self-consistent scheme of Budiansky &
    O'Connell (1976; see the module): zero from ``ε = 9/16`` on."""
    eps = float(eps)
    if eps >= 9.0 / 16.0:
        return {"young": 0.0, "shear": 0.0, "bulk": 0.0, "poisson": 0.0}

    def density(nub: float) -> float:
        return (
            45.0
            * (nu0 - nub)
            * (2.0 - nub)
            / (16.0 * (1.0 - nub**2) * (10.0 * nu0 - 3.0 * nu0 * nub - nub))
        )

    lo, hi = 0.0, float(nu0)  # the density falls from 9/16 to 0 as nub rises to nu0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if density(mid) > eps:
            lo = mid
        else:
            hi = mid
    nub = 0.5 * (lo + hi)
    return {
        "young": 1.0 - 16.0 * (1.0 - nub**2) * (10.0 - 3.0 * nub) * eps / (45.0 * (2.0 - nub)),
        "shear": 1.0 - 32.0 * (1.0 - nub) * (5.0 - nub) * eps / (45.0 * (2.0 - nub)),
        "bulk": 1.0 - 16.0 * (1.0 - nub**2) * eps / (9.0 * (1.0 - 2.0 * nub)),
        "poisson": nub,
    }


def mean_sine(law: OrientationDistribution | None, n: int = 16) -> float:
    """``E |n₁ × n₂|``, the mean sine of the angle between two normals of a law (``π/4`` for
    isotropic normals), from its rule of quadrature."""
    if law is None or isinstance(law, Isotropic):
        return math.pi / 4.0
    u, w = law.quadrature(n)
    u = np.asarray(u, dtype=float).reshape(-1, 3)
    s = np.linalg.norm(np.cross(u[:, None, :], u[None, :, :]), axis=2)
    return float(w @ s @ w)


# -- clusters -----------------------------------------------------------------------------------


def crack_clusters(n: int, pairs, displacements, lengths, periodic: bool):
    """The clusters of ``n`` cracks joined by their intersections (``pairs`` ``(i, j)`` and the
    displacements from the centre of ``i`` to that of ``j``): the label of the cluster of each
    crack, and for each cluster whether it wraps around the periodic box along each axis (two
    paths reaching one crack at images of it that differ by a period: an infinite cluster of
    the periodic medium)."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    disp = np.asarray(displacements, dtype=float).reshape(-1, 3)
    lengths = np.asarray(lengths, dtype=float)
    heads = np.concatenate([pairs[:, 0], pairs[:, 1]])
    tails = np.concatenate([pairs[:, 1], pairs[:, 0]])
    steps = np.concatenate([disp, -disp])
    order = np.argsort(heads, kind="stable")
    heads, tails, steps = heads[order], tails[order], steps[order]
    ptr = np.searchsorted(heads, np.arange(n + 1))
    label = np.full(n, -1, dtype=np.int64)
    pos = np.zeros((n, 3))
    wraps = []
    for s in range(n):
        if label[s] >= 0:
            continue
        k = len(wraps)
        label[s] = k
        pos[s] = 0.0
        wrap = np.zeros(3, dtype=bool)
        stack = [s]
        while stack:
            u = stack.pop()
            for e in range(ptr[u], ptr[u + 1]):
                v = tails[e]
                p = pos[u] + steps[e]
                if label[v] < 0:
                    label[v] = k
                    pos[v] = p
                    stack.append(int(v))
                elif periodic:
                    wrap |= np.abs(p - pos[v]) > 0.5 * lengths
        wraps.append(wrap)
    return label, np.asarray(wraps, dtype=bool).reshape(-1, 3)


# -- the structure ------------------------------------------------------------------------------


@register_kind
class CrackNetwork(ParticleStructure):
    """Flat cracks (phase 0) in a matrix (phase 1), as :class:`ParticleStructure` bodies of one
    primitive each (spheroids, discs or flat polygonal prisms), with the measures of the
    network: the areas, perimeters and volumes of the cracks, their intersections, clusters
    and percolation, their crack density tensors and the moduli of the cracked solid in the
    approximation of non-interacting cracks (see :mod:`morphogen.models.cracks`)."""

    kind = "crack_network"

    def crack_measures(self) -> dict[str, np.ndarray]:
        """The area and perimeter of the midplane of each crack, its volume, its radius ``a``
        (the major semi-axis) and the radius of the circular crack of the same ``A² / P``."""
        b = self.bodies
        n = len(b)
        area, perim, vol = np.zeros(n), np.zeros(n), np.zeros(n)
        p = b.params[b.start]
        codes = b.codes[b.start]
        for i in range(n):
            a, bb, c = p[i, :3]
            if codes[i] == K.ELLIPSOID:
                area[i] = math.pi * a * bb
                perim[i] = float(ellipse_perimeter(a, bb))
                vol[i] = 4.0 * math.pi * a * bb * c / 3.0
            elif codes[i] == K.CYLINDER:
                area[i] = math.pi * a * a
                perim[i] = 2.0 * math.pi * a
                vol[i] = 2.0 * c * area[i]
            else:
                v, _ = b.table.polyhedron(int(b.poly[b.start[i]]))
                ring = v[v[:, 2] > 0, :2] * [a, bb]
                ring = ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0]))]
                x, y = ring[:, 0], ring[:, 1]
                area[i] = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
                perim[i] = float(np.sum(np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)))
                vol[i] = 2.0 * c * area[i]
        safe = np.where(perim > 0, perim, 1.0)
        return {
            "area": area,
            "perimeter": perim,
            "volume": vol,
            "radius": p[:, 0].copy(),
            "equivalent_radius": np.cbrt(2.0 * area**2 / (math.pi * safe)),
        }

    @property
    def normals(self) -> np.ndarray:
        """The unit normals of the cracks (the third axes of their bodies)."""
        return self.bodies.rotations[:, :, 2].copy()

    def intersections(self) -> np.ndarray:
        """The pairs ``(i, j)`` of cracks that intersect (``i < j``)."""
        radius = self.crack_measures()["radius"]
        tol = 1e-9 * float(radius.mean()) if len(radius) else 0.0
        rows = self.contacts(tol)
        return rows[:, :2].astype(np.int64) if len(rows) else np.zeros((0, 2), dtype=np.int64)

    def _displacements(self, pairs) -> np.ndarray:
        c = self.bodies.centers
        d = c[pairs[:, 1]] - c[pairs[:, 0]]
        if self.domain.periodic:
            lengths = np.asarray(self.domain.lengths, dtype=float)
            d -= lengths * np.round(d / lengths)
        return d

    def extents(self) -> np.ndarray:
        """The half extents of the cracks along the axes (their support functions)."""
        b = self.bodies
        p = b.params[b.start]
        codes = b.codes[b.start]
        R = b.rotations
        out = np.zeros((len(b), 3))
        for i in range(len(b)):
            a, bb, c = p[i, :3]
            if codes[i] == K.ELLIPSOID:
                out[i] = np.linalg.norm(R[i] * [a, bb, c], axis=1)
            elif codes[i] == K.CYLINDER:
                u = R[i][:, 2]
                out[i] = a * np.sqrt(np.clip(1.0 - u * u, 0.0, None)) + c * np.abs(u)
            else:
                v, _ = b.table.polyhedron(int(b.poly[b.start[i]]))
                out[i] = np.max(np.abs((v * [a, bb, c]) @ R[i].T), axis=0)
        return out

    def clusters(self):
        """The cluster of each crack (labels), the size of each cluster, and the axes along
        which each percolates: wrapping around a periodic box (see :func:`crack_clusters`),
        or holding cracks across both faces of a box that is not periodic."""
        pairs = self.intersections()
        n = self.n_bodies
        label, wraps = crack_clusters(
            n,
            pairs,
            self._displacements(pairs),
            self.domain.lengths,
            bool(self.domain.periodic),
        )
        sizes = np.bincount(label, minlength=len(wraps)) if n else np.zeros(0, dtype=np.int64)
        if not self.domain.periodic and n:
            ext = self.extents()
            c = self.bodies.centers
            low = c - ext <= np.asarray(self.domain.lower)
            high = c + ext >= np.asarray(self.domain.upper)
            m = len(wraps)
            lows = np.zeros((m, 3), dtype=bool)
            highs = np.zeros((m, 3), dtype=bool)
            np.logical_or.at(lows, label, low)
            np.logical_or.at(highs, label, high)
            wraps = lows & highs
        return label, sizes, wraps

    def crack_density(self) -> float:
        """``ε = (2 / π V) Σ A² / P``."""
        m = self.crack_measures()
        return float(np.sum(m["equivalent_radius"] ** 3) / self.domain.volume)

    def density_tensors(self) -> tuple[np.ndarray, np.ndarray]:
        """The crack density tensors ``α, β`` (weights ``a³ / V``, ``a`` the radius of the
        circular crack of the same ``A² / P``)."""
        m = self.crack_measures()
        return crack_density_tensors(self.normals, m["equivalent_radius"] ** 3 / self.domain.volume)

    def effective_moduli(self, poisson_ratio: float = 0.25) -> dict[str, float]:
        """The moduli of the cracked solid over those of the matrix (Young's moduli along the
        axes, shear moduli, bulk modulus), in the approximation of non-interacting cracks."""
        nu = float(poisson_ratio)
        out = compliance_moduli(nia_compliance(*self.density_tensors(), nu))
        e0 = 1.0
        g0 = e0 / (2.0 * (1.0 + nu))
        k0 = e0 / (3.0 * (1.0 - 2.0 * nu))
        for key in ("shear_yz", "shear_xz", "shear_xy"):
            out[key] /= g0
        out["bulk"] /= k0
        return out

    def density_measures(self, poisson_ratio: float = 0.25) -> dict:
        """The number of cracks, their crack density, P32 and porosity, and the moduli of the
        cracked solid (non-interacting cracks) over those of the matrix."""
        n = self.n_bodies
        vol = self.domain.volume
        m = self.crack_measures()
        out: dict = {
            "n_cracks": n,
            "crack_density": float(np.sum(m["equivalent_radius"] ** 3) / vol),
            "p32": float(np.sum(m["area"]) / vol),
            "porosity": float(np.sum(m["volume"]) / vol),
        }
        if n:
            for key, value in self.effective_moduli(poisson_ratio).items():
                out[f"nia_{key}"] = float(value)
        return out

    def connectivity(self) -> dict:
        """The mean number of intersections per crack, the shares of the isolated cracks and
        of the largest cluster, and the axes along which the network percolates."""
        n = self.n_bodies
        pairs = self.intersections()
        _, sizes, wraps = self.clusters()
        degree = np.bincount(pairs.ravel(), minlength=n) if n else np.zeros(0)
        out: dict = {
            "mean_intersections": float(2.0 * len(pairs) / n) if n else 0.0,
            "isolated_fraction": float(np.mean(degree == 0)) if n else 0.0,
            "largest_cluster_fraction": float(sizes.max() / n) if n else 0.0,
        }
        spans = wraps.any(axis=0) if len(wraps) else np.zeros(3, dtype=bool)
        for k, axis in enumerate("xyz"):
            out[f"percolates_{axis}"] = bool(spans[k])
        return out

    def describe(self, poisson_ratio: float = 0.25) -> dict:
        """:meth:`density_measures` and :meth:`connectivity`."""
        return {**self.density_measures(poisson_ratio), **self.connectivity()}


# -- the model ----------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class Cracks(Model):
    """Pre-cracked media (see :mod:`morphogen.models.cracks`): flat cracks (spheroids, discs,
    polygons) of a law of diameters, an aperture, a law of normals (isotropic, sets of joints of
    Fisher's law), at a crack density, an area per unit volume or a number, placed as a Poisson
    process (free to intersect) or apart from one another; the clusters of their intersections,
    their percolation and the moduli of the cracked solid."""

    name = "cracks"
    family = "Cracked, interlocked and granular media"
    phases: ClassVar[dict[int, str]] = {0: "cracks", 1: "matrix"}
    count_label = "cracks"
    oriented: ClassVar[bool] = True

    shape: str = param(
        "spheroid",
        doc="spheroid (the penny-shaped crack: an oblate spheroid, elliptic for an elongation "
        "below 1), disc (a flat cylinder) or polygon (a flat prism on a regular polygon)",
        kind="str",
    )
    diameter: Distribution = param(
        Constant(0.2),
        doc="The diameter of the cracks (the major one of elliptic cracks, that of the circle "
        "about the polygons): a number or a law, e.g. {type: power_law, exponent: 3, low: "
        "0.05, high: 0.4}",
        kind="distribution",
        unit="length",
    )
    aspect_ratio: float = param(
        0.02, doc="The aperture of the cracks over their diameter", kind="fraction"
    )
    elongation: float = param(
        1.0, doc="The minor over the major diameter (spheroid, polygon)", kind="fraction"
    )
    sides: int = param(6, doc="polygon: the number of its sides", kind="int")
    crack_density: float | None = param(
        None,
        doc="The crack density of Budiansky & O'Connell, (2 / π V) Σ A² / P (N <a³> / V for "
        "circular cracks of radius a)",
    )
    p32: float | None = param(
        None, doc="The area of the cracks per unit volume (one face)", unit="1/length"
    )
    number: int | None = param(None, doc="The number of cracks in a periodic box", kind="int")
    normals: OrientationDistribution | None = param(
        None,
        doc="The law of the normals of the cracks (default isotropic), e.g. {type: "
        "von_mises_fisher, kappa: 30, axis: [0, 0, 1]} for a set of joints of Fisher's law "
        "about its pole, a mixture for several sets",
        kind="orientation",
    )
    placement: str = param(
        "poisson",
        doc="poisson (uniform independent centres: the cracks intersect) or separated "
        "(random sequential addition, no two cracks closer than gap)",
        kind="str",
    )
    gap: float = param(
        0.0, doc="separated: the smallest distance between two cracks", unit="length"
    )
    poisson_ratio: float = param(
        0.25, doc="The Poisson's ratio of the matrix, for the effective moduli"
    )
    max_attempts: int | None = param(
        None,
        doc="separated: the largest number of trials (default 10000 per crack)",
        kind="int",
    )

    def _validate(self) -> None:
        if self.shape not in CRACK_SHAPES:
            raise ValueError(f"shape: one of {', '.join(CRACK_SHAPES)}, got {self.shape!r}")
        given = [x is not None for x in (self.crack_density, self.p32, self.number)]
        if sum(given) != 1:
            raise ValueError("give exactly one of crack_density, p32 and number")
        if self.crack_density is not None:
            check_positive(self.crack_density, "crack_density")
        if self.p32 is not None:
            check_positive(self.p32, "p32")
        if self.number is not None and self.number < 0:
            raise ValueError("number: non-negative")
        if not 0.0 < self.aspect_ratio < 1.0:
            raise ValueError(f"aspect_ratio: between 0 and 1, got {self.aspect_ratio!r}")
        if not 0.0 < self.elongation <= 1.0:
            raise ValueError(f"elongation: in (0, 1], got {self.elongation!r}")
        if self.shape == "disc" and self.elongation != 1.0:
            raise ValueError("disc: circular (elongation 1); use spheroid for elliptic cracks")
        if self.sides < 3:
            raise ValueError(f"sides: 3 or more, got {self.sides!r}")
        if self.placement not in CRACK_PLACEMENTS:
            raise ValueError(
                f"placement: one of {', '.join(CRACK_PLACEMENTS)}, got {self.placement!r}"
            )
        check_positive(self.gap, "gap", allow_zero=True)
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError(f"poisson_ratio: in (-1, 0.5), got {self.poisson_ratio!r}")
        if self.max_attempts is not None and self.max_attempts < 1:
            raise ValueError("max_attempts: positive")

    # -- measures ---------------------------------------------------------------------

    def _unit(self) -> tuple[float, float, float]:
        """The area, perimeter and volume of a crack of major semi-axis 1."""
        area, perim = unit_measures(self.shape, self.elongation, self.sides)
        vol = unit_volume(self.shape, self.elongation, self.sides, self.aspect_ratio)
        return area, perim, vol

    def _radius_moment(self, k: int) -> float:
        return self.diameter.moment(k) / 2.0**k

    def mean_measure(self) -> float:
        """``E[2 A² / (π P)]``, the mean contribution of a crack to ``ε V``."""
        area, perim, _ = self._unit()
        return 2.0 * area**2 / (math.pi * perim) * self._radius_moment(3)

    def density(self, domain: Domain | None = None) -> float | None:
        """The number of cracks per unit volume."""
        if self.crack_density is not None:
            return self.crack_density / self.mean_measure()
        if self.p32 is not None:
            return self.p32 / (self._unit()[0] * self._radius_moment(2))
        return None if domain is None else self.number / domain.volume

    def expected_count(self, domain: Domain) -> float | None:
        n = self.density(domain)
        return None if n is None else n * domain.volume

    # -- realizations -----------------------------------------------------------------

    def _radii(self, rng, volume: float) -> np.ndarray:
        """The radii of the cracks of a box of a volume: a number, or drawn until the sum of
        their measures reaches the crack density or the area per unit volume."""
        if self.number is not None:
            return 0.5 * self.diameter.sample(rng, self.number)
        area, perim, _ = self._unit()
        if self.crack_density is not None:
            target = self.crack_density * volume
            unit, power = 2.0 * area**2 / (math.pi * perim), 3
        else:
            target = self.p32 * volume
            unit, power = area, 2
        mean = unit * self._radius_moment(power)
        a = np.empty(0)
        while True:
            a = np.concatenate([a, 0.5 * self.diameter.sample(rng, int(1.1 * target / mean) + 16)])
            cum = np.cumsum(unit * a**power)
            if cum[-1] >= target:
                break
        k = int(np.searchsorted(cum, target))
        n = k + 1 if k == 0 or cum[k] - target <= target - cum[k - 1] else k
        return a[:n]

    def _bodies(self, rng, radii) -> Bodies:
        n = len(radii)
        law = self.normals or Isotropic()
        axes = axes_from_directions(np.asarray(law.sample(rng, n)).reshape(-1, 3), rng)
        a = np.asarray(radii, dtype=float)
        b = a if self.shape == "disc" else self.elongation * a
        params = np.stack([a, b, self.aspect_ratio * a, np.zeros(n)], axis=1)
        phases = np.zeros(n)
        if self.shape == "polygon":
            table = PolyhedronTable.build([polygon_prism(self.sides)], ["polygon"])
            return Bodies.single(np.zeros((n, 3)), axes, phases, K.POLYHEDRON, params, 0, table)
        code = K.ELLIPSOID if self.shape == "spheroid" else K.CYLINDER
        return Bodies.single(np.zeros((n, 3)), axes, phases, code, params)

    def generate(self, domain: Domain, seed: SeedLike = None) -> CrackNetwork:
        rng, seed_info = make_rng(seed)
        r_max = 0.5 * float(self.diameter.upper()) * math.hypot(1.0, self.aspect_ratio)
        box_domain = domain if domain.periodic else domain.dilated(r_max + self.gap)
        box = np.asarray(box_domain.lengths, dtype=float)
        if domain.periodic and np.any(box < 4.0 * r_max + 2.0 * self.gap):
            raise ValueError(
                "the cracks are too large for the periodic box: each side must span twice "
                "their largest diameter (and gap)"
            )
        radii = np.sort(self._radii(rng, box_domain.volume))[::-1]
        bodies = self._bodies(rng, radii)
        if self.placement == "poisson":
            centres = rng.random((len(bodies), 3)) * box
        else:
            attempts = self.max_attempts or 10_000 * max(len(bodies), 1)
            centres = random_addition(
                bodies, box, periodic=True, gap=self.gap, rng=rng, max_attempts=attempts
            )
        bodies.centers = box_domain.lower + centres
        process = None
        if not domain.periodic:  # the densities of the process, over the box of generation
            whole = CrackNetwork(box_domain, bodies, 1).density_measures(self.poisson_ratio)
            process = {k: v for k, v in whole.items() if k != "n_cracks"}
            bodies = bodies.subset(domain.distance_to_box(bodies.centers) <= bodies.body_radii())
        out = CrackNetwork(domain, bodies, 1, model=self, seed=seed_info)
        summary = {"placement": self.placement, **out.describe(self.poisson_ratio)}
        if process is not None:
            summary.update(process)
        out.metadata["summary"] = summary
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        n_v = self.density(domain)
        area, perim, vol = self._unit()
        out: dict[str, float] = {
            "mean_area": area * self._radius_moment(2),
            "mean_perimeter": perim * self._radius_moment(1),
        }
        if n_v is None:
            return out
        eps = n_v * self.mean_measure()
        out["number_density"] = n_v
        out["crack_density"] = eps
        out["p32"] = n_v * out["mean_area"]
        porosity = n_v * vol * self._radius_moment(3)
        out["porosity"] = 1.0 - math.exp(-porosity) if self.placement == "poisson" else porosity
        sine = mean_sine(self.normals)
        out["mean_sine"] = sine
        out["excluded_volume"] = 2.0 * sine / math.pi * out["mean_area"] * out["mean_perimeter"]
        out["mean_intersections"] = (
            n_v * out["excluded_volume"] if self.placement == "poisson" else 0.0
        )
        nu = self.poisson_ratio
        law = self.normals or Isotropic()
        u, w = law.quadrature(16)
        alpha, beta = crack_density_tensors(np.asarray(u).reshape(-1, 3), eps * np.asarray(w))
        moduli = compliance_moduli(nia_compliance(alpha, beta, nu))
        for axis in "xyz":
            out[f"nia_young_{axis}"] = float(moduli[f"young_{axis}"])
        if self.normals is None or isinstance(self.normals, Isotropic):
            for key, value in isotropic_nia(eps, nu).items():
                out[f"nia_{key}"] = value
            for key, value in self_consistent(eps, nu).items():
                out[f"self_consistent_{key}"] = value
        return out
