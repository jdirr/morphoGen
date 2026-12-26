"""The strain and the stress of each grain of a polycrystal under a macroscopic strain, without
a full-field computation: the self-consistent estimate, then the interactions of the grains
with their neighbours.

**The grain in the aggregate** (:class:`Polycrystal`). A grain is a sphere (or a spheroid,
all of the same shape and axis) of its own crystal in the homogeneous medium that the whole
aggregate makes, the self-consistent one (:mod:`morphogen.homogenization.polycrystal`). Under
the macroscopic strain ``E`` and the change of temperature ``ΔT`` its mean strain is

    (I + P (C_g - C_0)) ε_g = E + P (C_g α_g - β_0) ΔT,

``P`` Hill's polarization tensor, ``C_g`` and ``α_g`` the stiffness and the expansion of the
grain in the axes of the sample, ``C_0`` the self-consistent stiffness, and ``β_0 = C_0 α_0
= <B_gᵀ C_g α_g>`` (``B_g`` the inverse of the matrix on the left), for which the mean strain
of the grains is ``E`` and their mean stress ``C_0 (E - α_0 ΔT)``. Its mean stress is ``σ_g =
C_g (ε_g - α_g ΔT)``. Without a texture (``orientations=None``) the medium is isotropic and
its two moduli are found exactly, from the invariants of the tensors of one crystal instead
of a sum over orientations.

**The neighbours** (``centres`` and ``volumes`` of the grains). Two grains of the same
orientation do not have the same stress: a stiff neighbour in line with the load carries
part of it. In the medium ``C_0`` the grain ``h`` is a uniform polarization ``τ_h = (C_h -
C_0) ε_h - (C_h α_h - β_0) ΔT`` over its volume, and its strain in another grain is the
integral of the Green operator over the two:

    ε_g + P τ_g + Σ_h T_gh τ_h = E_g,    T_gh = <∫_h Γ(x - x') dx'>_g.

The Green function of an isotropic medium is biharmonic, so that its mean over a ball of
radius ``a`` is ``f + a²/10 ∇²f`` exactly, and for two balls apart

    T_gh = V_h (1 + (a_g² + a_h²) / 10 ∇²) Γ(x_g - x_h),

a closed form in ``R⁻³`` and ``R⁻⁵`` (Berveiller, Fassi-Fehri & Hihi 1987; Molinari & El
Mouden 1996). The balls have the volumes of the grains; where two neighbours are nearer than
the sum of their radii (grains are not balls), both radii of the ``R⁻⁵`` term are reduced to
touch. There is nothing to fit and nothing to learn. The sum runs over the grains within
``reach`` mean diameters; the polarizations of the self-consistent medium have no mean, so
that what lies beyond adds up to little. The linear system (six unknowns per grain) is
solved by GMRES, its operator applied without being stored. In a textured polycrystal, whose
medium is not isotropic, the terms ``T_gh`` take the nearest isotropic medium (Voigt's
average); the term of the grain itself keeps the anisotropic one.

**How good it is** (``docs/theory.md``, §391). Against the full fields of periodic Voronoi
polycrystals of a nickel alloy (anisotropy 2.7) in tension, the von Mises stress of the
grains has an error of 17 % (root mean square) when each has the macroscopic stress, 6.4 %
with the self-consistent strains and 4.2 % with the neighbours; about 1 % more for the grains
at a free surface, whose images are not taken into account.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

from morphogen.homogenization.materials import isotropic_matrix, rotate_stiffness, voigt_average
from morphogen.homogenization.polycrystal import (
    _compliance_to_mandel,
    from_mandel,
    polarization_tensor,
    self_consistent,
    to_mandel,
)
from morphogen.orientations import euler_to_matrix, random_orientations

__all__ = [
    "REACH",
    "GrainFields",
    "Polycrystal",
    "sphere_interaction",
    "sphere_polarization",
]

#: The neighbours of a grain: those within this number of diameters of an average grain
REACH = 3.0
#: The orientations that stand for a uniform texture where a sample is needed
SAMPLE = 2000
#: Voigt's order
_I = np.array([0, 1, 2, 1, 2, 0])
_J = np.array([0, 1, 2, 2, 0, 1])
_ENGINEERING = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


def _to_voigt(tensors, *, strain: bool) -> np.ndarray:
    """Symmetric tensors (... x 3 x 3) in Voigt's order (engineering shears of a strain)."""
    out = np.asarray(tensors, dtype=float)[..., _I, _J]
    return out * _ENGINEERING if strain else out


def sphere_polarization(bulk: float, shear: float) -> np.ndarray:
    """Hill's polarization tensor of a ball in an isotropic medium (6 x 6, stresses in Voigt's
    order to engineering strains), in closed form (Eshelby 1957)."""
    volumetric = 1.0 / (3.0 * bulk + 4.0 * shear)
    deviatoric = 3.0 * (bulk + 2.0 * shear) / (5.0 * shear * (3.0 * bulk + 4.0 * shear))
    p = np.zeros((6, 6))
    p[:3, :3] = volumetric / 3.0 + deviatoric * (np.eye(3) - 1.0 / 3.0)
    p[3:, 3:] = 2.0 * deviatoric * np.eye(3)
    return p


def _isotropic_part(mandel) -> tuple[float, float]:
    """The two invariants (volumetric, deviatoric) of a fourth-order tensor in Mandel's basis:
    those of its mean over all the rotations."""
    m = np.asarray(mandel)
    volumetric = float(m[:3, :3].sum()) / 3.0
    return volumetric, (float(np.trace(m)) - volumetric) / 5.0


@njit(cache=True, fastmath=False)
def _pair(x, y, z, reach2, volume, shear, ratio, t, out):
    """Adds to ``out`` (engineering strain) minus the strain that the polarization ``t``
    (Voigt) of a ball of ``volume`` gives to another one at ``(x, y, z)``, ``reach2 = a² + b²``
    and ``ratio = 1 / (2 (1 - ν))``: ``T_gh t`` of the module."""
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    n0, n1, n2 = x / r, y / r, z / r
    q0 = t[0] * n0 + t[5] * n1 + t[4] * n2
    q1 = t[5] * n0 + t[1] * n1 + t[3] * n2
    q2 = t[4] * n0 + t[3] * n1 + t[2] * n2
    s = q0 * n0 + q1 * n1 + q2 * n2
    trace = t[0] + t[1] + t[2]
    i3 = 1.0 / (r2 * r)
    g5 = 0.2 * reach2 / r2  # (the Laplacian of the fourth derivatives of r, over R⁻³)
    # the derivatives of 1/r and of r contracted with t, over R⁻³: coefficients of
    # δ, t, n⊗n and q⊗n + n⊗q
    delta = ratio * ((-trace + 3.0 * s) + g5 * (3.0 * trace - 15.0 * s))
    itself = -2.0 + ratio * 2.0 * (1.0 - 3.0 * g5)
    normal = ratio * ((3.0 * trace - 15.0 * s) + g5 * (-15.0 * trace + 105.0 * s))
    mixed = 3.0 - ratio * (6.0 - 30.0 * g5)
    f = -volume * i3 / (8.0 * math.pi * shear)
    a = -delta
    b = -normal
    out[0] += f * (a + itself * t[0] + b * n0 * n0 + 2.0 * mixed * q0 * n0)
    out[1] += f * (a + itself * t[1] + b * n1 * n1 + 2.0 * mixed * q1 * n1)
    out[2] += f * (a + itself * t[2] + b * n2 * n2 + 2.0 * mixed * q2 * n2)
    out[3] += 2.0 * f * (itself * t[3] + b * n1 * n2 + mixed * (q1 * n2 + q2 * n1))
    out[4] += 2.0 * f * (itself * t[4] + b * n2 * n0 + mixed * (q2 * n0 + q0 * n2))
    out[5] += 2.0 * f * (itself * t[5] + b * n0 * n1 + mixed * (q0 * n1 + q1 * n0))


def sphere_interaction(separation, radii, bulk: float, shear: float) -> np.ndarray:
    """The interaction ``T_gh`` (6 x 6) of two balls apart in an isotropic medium: the mean
    engineering strain over the first (radius ``radii[0]``) of a uniform polarization of the
    second (``radii[1]``), a stress in Voigt's order, is ``-T_gh τ_h``; ``separation`` the
    vector from the second to the first (see the module)."""
    d = np.asarray(separation, dtype=float).reshape(3)
    a, b = (float(r) for r in radii)
    if np.linalg.norm(d) < (a + b) * (1.0 - 1e-12):
        raise ValueError("sphere_interaction: two balls that do not overlap")
    ratio = _green_ratio(bulk, shear)
    out = np.zeros((6, 6))
    for k in range(6):
        t = np.zeros(6)
        t[k] = 1.0
        column = np.zeros(6)
        _pair(
            d[0],
            d[1],
            d[2],
            a * a + b * b,
            4.0 / 3.0 * math.pi * b**3,
            float(shear),
            ratio,
            t,
            column,
        )
        out[:, k] = column
    return out


def _green_ratio(bulk: float, shear: float) -> float:
    """``1 / (2 (1 - ν))`` of an isotropic medium."""
    return (3.0 * bulk + shear) / (3.0 * bulk + 4.0 * shear)


@njit(parallel=True, cache=True)
def _interactions(starts, others, centres, radii, volumes, period, shear, ratio, tau, out):
    """``out_g = Σ_h T_gh τ_h`` over the neighbours of each grain (compressed rows)."""
    for g in prange(len(starts) - 1):
        acc = np.zeros(6)
        for k in range(starts[g], starts[g + 1]):
            h = others[k]
            x = centres[g, 0] - centres[h, 0]
            y = centres[g, 1] - centres[h, 1]
            z = centres[g, 2] - centres[h, 2]
            if period[0] > 0.0:
                x -= period[0] * np.round(x / period[0])
            if period[1] > 0.0:
                y -= period[1] * np.round(y / period[1])
            if period[2] > 0.0:
                z -= period[2] * np.round(z / period[2])
            touch = radii[g] + radii[h]
            near = min(1.0, (x * x + y * y + z * z) / (touch * touch))
            reach2 = (radii[g] ** 2 + radii[h] ** 2) * near
            _pair(x, y, z, reach2, volumes[h], shear, ratio, tau[h], acc)
        for r in range(6):
            out[g, r] = acc[r]


def _neighbours(centres, diameters, reach: float, period) -> tuple[np.ndarray, np.ndarray]:
    """The neighbours of each grain as compressed rows: those within ``reach`` times the
    larger of the two diameters."""
    n = len(centres)
    largest = reach * float(diameters.max())
    points, box = centres, None
    if np.any(period > 0.0):
        if np.any((period > 0.0) & (largest > 0.5 * period)):
            largest = min(largest, 0.5 * float(period[period > 0.0].min()))
        box = np.where(period > 0.0, period, 0.0)  # (0: not periodic)
        points = np.where(
            period > 0.0, np.mod(centres, np.where(period > 0.0, period, 1.0)), centres
        )
    tree = cKDTree(points, boxsize=box)
    pairs = tree.query_pairs(largest, output_type="ndarray")
    if len(pairs) and np.ptp(diameters) > 1e-12 * largest:
        d = centres[pairs[:, 0]] - centres[pairs[:, 1]]
        d -= np.where(period > 0.0, period * np.round(d / np.where(period > 0.0, period, 1.0)), 0.0)
        wide = reach * np.maximum(diameters[pairs[:, 0]], diameters[pairs[:, 1]])
        pairs = pairs[(d**2).sum(axis=1) <= wide**2]
    first = np.concatenate([pairs[:, 0], pairs[:, 1]])
    second = np.concatenate([pairs[:, 1], pairs[:, 0]])
    order = np.lexsort((second, first))
    starts = np.concatenate([[0], np.cumsum(np.bincount(first, minlength=n))])
    return starts.astype(np.int64), second[order].astype(np.int64)


@dataclass(frozen=True)
class GrainFields:
    """The mean ``strain`` (engineering shears) and ``stress`` of each grain (n x 6, Voigt's
    order, in the axes of the sample), and the number of ``iterations`` of the interactions
    (0 without the neighbours)."""

    strain: np.ndarray
    stress: np.ndarray
    iterations: int = 0

    def __len__(self) -> int:
        return len(self.stress)


class Polycrystal:
    """A polycrystal of one crystal (see the module): ``crystal`` its
    :class:`~morphogen.homogenization.Material` (or a 6 x 6 stiffness), ``orientations`` the
    texture (n x 3 Euler angles of Bunge in degrees, with their ``weights``; None for a
    uniform one), the grains spheroids of semi-axes ``(1, 1, aspect)`` along ``axis`` (balls
    by default; a uniform texture has balls), and a ``density``."""

    def __init__(
        self,
        crystal,
        orientations=None,
        weights=None,
        *,
        aspect: float = 1.0,
        axis: int = 2,
        density: float | None = None,
        name: str = "polycrystal",
    ):
        if hasattr(crystal, "matrix"):
            self.crystal = np.asarray(crystal.matrix("elastic"), dtype=float)
            expansion = crystal.expansion_tensor() if crystal.expands else np.zeros((3, 3))
            density = crystal.density if density is None else density
        else:
            self.crystal = np.asarray(crystal, dtype=float)
            expansion = np.zeros((3, 3))
        if self.crystal.shape != (6, 6) or np.linalg.eigvalsh(to_mandel(self.crystal)).min() <= 0:
            raise ValueError("crystal: a positive definite 6 x 6 stiffness (Voigt's order)")
        self.crystal_expansion = np.asarray(expansion, dtype=float)
        self.aspect, self.axis = float(aspect), int(axis)
        if not (0.0 < self.aspect < math.inf):
            raise ValueError("aspect: positive and finite")
        self.density = None if density is None else float(density)
        self.name = name
        self.uniform = orientations is None
        if self.uniform:
            if self.aspect != 1.0:
                raise ValueError(
                    "aspect: a uniform texture takes balls; elongated grains take "
                    "their orientations"
                )
            if weights is not None:
                raise ValueError("weights: with the orientations")
            self.orientations = random_orientations(np.random.default_rng(0), SAMPLE)
            self.weights = np.full(SAMPLE, 1.0 / SAMPLE)
            self._isotropic()
        else:
            self.orientations = np.asarray(orientations, dtype=float).reshape(-1, 3)
            n = len(self.orientations)
            w = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
            if n == 0 or w.shape != (n,) or np.any(w < 0) or not w.sum() > 0:
                raise ValueError("orientations: one at least, with one weight each (>= 0)")
            self.weights = w / w.sum()
            self._textured()
        self._effective = None

    # -- the medium ----------------------------------------------------------------------------

    def _isotropic(self, tolerance: float = 1e-13, max_iterations: int = 500) -> None:
        """The medium of a uniform texture: the means over the rotations of ``B`` and ``C B``
        are given by their invariants."""
        cm = to_mandel(self.crystal)
        volumetric, deviatoric = _isotropic_part(cm)
        bulk, shear = volumetric / 3.0, deviatoric / 2.0
        for _ in range(max_iterations):
            medium = isotropic_matrix(bulk - 2.0 * shear / 3.0, shear)
            b = np.linalg.inv(
                np.eye(6)
                + _compliance_to_mandel(sphere_polarization(bulk, shear)) @ (cm - to_mandel(medium))
            )
            bv, bd = _isotropic_part(b)
            cv, cd = _isotropic_part(cm @ b)
            new_bulk, new_shear = cv / bv / 3.0, cd / bd / 2.0
            moved = max(abs(new_bulk / bulk - 1.0), abs(new_shear / shear - 1.0))
            bulk, shear = new_bulk, new_shear
            if moved <= tolerance:
                break
        self.bulk, self.shear = float(bulk), float(shear)
        self.stiffness = isotropic_matrix(bulk - 2.0 * shear / 3.0, shear)
        self.polarization = sphere_polarization(bulk, shear)
        # β_0 = <Bᵀ C α>: the mean of a second-order tensor is a third of its trace
        b = np.linalg.inv(np.eye(6) + self.polarization @ (self.crystal - self.stiffness))
        eigen = b.T @ self.crystal @ _to_voigt(self.crystal_expansion, strain=True)
        self.thermal_stress = np.concatenate([np.full(3, eigen[:3].sum() / 3.0), np.zeros(3)])

    def _textured(self) -> None:
        """The medium of the orientations given."""
        grains = rotate_stiffness(self.crystal, self.orientations)
        solved = self_consistent(grains, self.weights, aspect=self.aspect, axis=self.axis)
        self.stiffness = from_mandel(to_mandel(solved.stiffness))
        self.polarization = polarization_tensor(self.stiffness, self.aspect, axis=self.axis)
        self.bulk, self.shear = voigt_average(self.stiffness)
        b = np.linalg.inv(np.eye(6) + self.polarization @ (grains - self.stiffness))
        eigen = np.einsum("nij,nj->ni", grains, self.expansions(self.orientations))
        self.thermal_stress = np.einsum("n,nji,nj->i", self.weights, b, eigen)

    @property
    def expansion(self) -> np.ndarray:
        """The strain of a unit change of temperature of the polycrystal free of stress
        (3 x 3, in the axes of the sample)."""
        e = np.linalg.solve(self.stiffness, self.thermal_stress) / _ENGINEERING
        return np.array([[e[0], e[5], e[4]], [e[5], e[1], e[3]], [e[4], e[3], e[2]]])

    @property
    def expands(self) -> bool:
        return bool(np.any(self.crystal_expansion != 0.0))

    def stiffnesses(self, orientations) -> np.ndarray:
        """The stiffnesses of grains (n x 6 x 6) in the axes of the sample."""
        return rotate_stiffness(self.crystal, np.asarray(orientations, float).reshape(-1, 3))

    def expansions(self, orientations) -> np.ndarray:
        """The thermal strains of a unit change of temperature of grains (n x 6, engineering
        shears) in the axes of the sample."""
        g = euler_to_matrix(np.asarray(orientations, dtype=float).reshape(-1, 3))
        turned = np.einsum("nki,kl,nlj->nij", g, self.crystal_expansion, g)
        return _to_voigt(turned, strain=True)

    def draw(self, rng, n: int) -> np.ndarray:
        """The orientations of ``n`` grains drawn in the texture."""
        if self.uniform:
            return random_orientations(rng, n)
        return self.orientations[rng.choice(len(self.orientations), size=n, p=self.weights)]

    def effective(self):
        """The :class:`~morphogen.structures.material.EffectiveMaterial` of the polycrystal,
        for the analysis of a part; its local stresses are those of its grains."""
        from morphogen.structures.material import EffectiveMaterial

        if self._effective is None:
            self._effective = EffectiveMaterial(
                self.stiffness,
                density=self.density,
                cell=self,
                method="self-consistent",
                name=self.name,
                expansion=self.expansion if self.expands else None,
            )
        return self._effective

    # -- the grains ----------------------------------------------------------------------------

    def concentrations(self, orientations) -> np.ndarray:
        """The strain concentration tensors of grains (n x 6 x 6, engineering strains)."""
        difference = self.stiffnesses(orientations) - self.stiffness
        return np.linalg.inv(np.eye(6) + self.polarization @ difference)

    def localize(
        self,
        strains,
        orientations,
        changes=None,
        *,
        centres=None,
        volumes=None,
        reach: float = REACH,
        period=None,
        tolerance: float = 1e-8,
    ) -> GrainFields:
        """The mean strain and stress of grains of the ``orientations`` given (n x 3) under the
        macroscopic ``strains`` (6, or one per grain, engineering shears) and ``changes`` of
        temperature. With their ``centres`` (n x 3) and ``volumes``, the interactions of the
        grains within ``reach`` diameters are added (see the module), over a ``period`` (three
        lengths, 0 or None for an axis without one) when it is given."""
        angles = np.asarray(orientations, dtype=float).reshape(-1, 3)
        n = len(angles)
        e = np.array(np.broadcast_to(np.asarray(strains, dtype=float), (n, 6)))
        dt = (
            np.zeros(n)
            if changes is None
            else np.array(np.broadcast_to(np.asarray(changes, dtype=float), (n,)))
        )
        grains = self.stiffnesses(angles)
        difference = grains - self.stiffness
        inverse = np.linalg.inv(np.eye(6) + self.polarization @ difference)
        thermal = self.expansions(angles) * dt[:, None]
        # the polarization of the temperature, (C_g α_g - β_0) ΔT
        heat = np.einsum("nij,nj->ni", grains, thermal) - self.thermal_stress * dt[:, None]
        strain = np.einsum("nij,nj->ni", inverse, e + heat @ self.polarization.T)
        iterations = 0
        if (centres is None) != (volumes is None):
            raise ValueError("localize: the centres of the grains with their volumes")
        if centres is not None and n > 1:
            strain, iterations = self._with_neighbours(
                strain, inverse, difference, heat, centres, volumes, reach, period, tolerance
            )
        stress = np.einsum("nij,nj->ni", grains, strain - thermal)
        return GrainFields(strain, stress, iterations)

    def _with_neighbours(
        self, start, inverse, difference, heat, centres, volumes, reach, period, tolerance
    ):
        from scipy.sparse.linalg import LinearOperator, gmres

        if self.aspect != 1.0:
            raise ValueError("localize: the interactions are those of balls (aspect 1)")
        n = len(start)
        x = np.ascontiguousarray(np.asarray(centres, dtype=float).reshape(-1, 3))
        v = np.asarray(volumes, dtype=float).reshape(-1)
        if x.shape != (n, 3) or v.shape != (n,) or not np.all(v > 0.0):
            raise ValueError(f"localize: a centre and a positive volume for each of the {n} grains")
        if not reach > 0.0:
            raise ValueError("localize: reach positive")
        box = np.zeros(3)
        if period is not None:
            box = np.array([0.0 if p is None else float(p) for p in np.broadcast_to(period, (3,))])
        radii = np.cbrt(0.75 * v / math.pi)
        starts, others = _neighbours(x, 2.0 * radii, float(reach), box)
        if not len(others):
            return start, 0
        ratio = _green_ratio(self.bulk, self.shear)

        def spread(tau):
            out = np.empty((n, 6))
            _interactions(
                starts, others, x, radii, v, box, self.shear, ratio, np.ascontiguousarray(tau), out
            )
            return np.einsum("nij,nj->ni", inverse, out)

        def apply(vector):
            strain = vector.reshape(n, 6)
            return (strain + spread(np.einsum("nij,nj->ni", difference, strain))).ravel()

        rhs = (start + spread(heat)).ravel()
        count = [0]

        def step(_):
            count[0] += 1

        solution, failed = gmres(
            LinearOperator((6 * n, 6 * n), matvec=apply, dtype=float),
            rhs,
            x0=start.ravel(),
            rtol=tolerance,
            atol=0.0,
            restart=40,
            maxiter=10,
            callback=step,
            callback_type="pr_norm",
        )
        if failed:
            raise RuntimeError(
                f"localize: the interactions of the grains did not converge ({count[0]} iterations)"
            )
        return solution.reshape(n, 6), count[0]

    # -- as the cell of a part -----------------------------------------------------------------

    def stress(self, strain, change: float = 0.0) -> np.ndarray:
        """The stresses of the grains of the texture (its orientations, or a sample of a
        uniform one) under a mechanical strain (less the thermal strain of the polycrystal)
        and a change of temperature: the local stresses of a part made of it."""
        total = np.asarray(strain, dtype=float).reshape(6)
        if change:
            total = total + float(change) * _to_voigt(self.expansion, strain=True)
        return self.localize(total, self.orientations, float(change)).stress

    def peaks(self, strains, changes=None) -> dict[str, np.ndarray]:
        """The largest, the 99th percentile and the mean of the von Mises stresses of the
        grains (:meth:`stress`) under each strain (m x 6) and change of temperature."""
        from morphogen.structures.material import CellFields

        unit = np.stack([self.stress(row) for row in np.eye(6)])
        heat = self.stress(np.zeros(6), 1.0) if self.expands else None
        return CellFields(unit, self.weights, "self-consistent", heat).peaks(strains, changes)
