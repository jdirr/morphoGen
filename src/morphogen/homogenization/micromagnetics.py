"""Micromagnetics of microstructures: magnetic domains and their evolution in a field
(theory.md §138).

A ferromagnetic phase (:class:`Ferromagnet`) has a saturation magnetization ``Ms``
(A/m), an exchange stiffness ``A`` (J/m) and a magnetocrystalline anisotropy ``K1``
(J/m³): uniaxial, its easy axis the third axis of the crystal frame of each grain, or
cubic along the three axes of that frame. Its magnetization ``M = Ms m``, ``|m| = 1``,
takes the states of least micromagnetic energy (Brown 1963; Aharoni 1996)::

    E = ∫ [A |∇m|² + f_K(m) − μ0 Ms m·H_a − (μ0/2) Ms m·H_d] dV,

the exchange, the anisotropy (uniaxial ``f_K = K1 (1 − (m·u)²)``, cubic ``f_K = K1
(m1²m2² + m2²m3² + m3²m1²)`` in the axes of the crystal), the energy of the applied field
``H_a`` and the magnetostatic energy of the demagnetizing field ``H_d``, which the
magnetization itself makes (``div(H_d + M) = 0``, ``curl H_d = 0``).

On the voxels of a periodic cell the exchange is the discrete Laplacian of ``m`` (the
harmonic mean of the stiffnesses of two neighbours, none across a voxel that is not
magnetic, and a fraction ``coupling`` of it between two grains: their exchange through
their boundary), and the demagnetizing field the FFT projection ``Ĥ_d(k) = −k (k·M̂(k)) /
|k|²`` of the magnetization (Moulinec & Suquet's operator of magnetostatics), its mean
``−N ⟨M⟩`` that of the specimen (``N`` its demagnetizing tensor: zero in an infinite
medium or a long rod along the field, 1/3 in a sphere, ``diag(0, 0, 1)`` in a thin film
normal to z). The effective field ``H_eff = −(1 / μ0 Ms) δE/δm`` drives the
Landau-Lifshitz-Gilbert equation::

    dm/dt = −γ0 / (1 + α²) [m × H_eff + α m × (m × H_eff)],

integrated in time by adaptive steps of Bogacki and Shampine (:meth:`Micromagnet.llg`:
the precession and the damping of the domains), and its damping alone — the steepest
descent of the energy on the sphere — by the steps of Barzilai and Borwein (Exl et al.
2014) until the torque ``|m × H_eff|`` falls below a tolerance (:meth:`Micromagnet.relax`).
:func:`hysteresis` relaxes the domains at each field of a loop: the magnetization along
the field, the remanence and the coercive field, and the domains along the loop.

A magnetostrictive phase (``magnetostriction``: ``λ100`` and ``λ111`` of a cubic crystal,
one ``λs`` for an isotropic one) strains freely with its magnetization, in the axes of
its crystal (Becker & Döring 1939; Chikazumi 1997)::

    ε*_ii = (3/2) λ100 (α_i² − 1/3),   ε*_ij = (3/2) λ111 α_i α_j  (i ≠ j),

``α`` the direction cosines of ``m`` in those axes. The strain of a state is the mean of
the free strains of its voxels (:meth:`Micromagnet.strain`; exact for a cell of uniform
elasticity, whose mean stress vanishes; the domains of a demagnetized crystal leave none,
the saturation of an isotropic polycrystal ``(2 λ100 + 3 λ111) / 5`` along the field), and
along a hysteresis loop its magnetostriction, the butterfly curve. An applied ``stress``
``σ`` adds the magnetoelastic energy ``−σ : ε*(m)`` (the Villari effect: a uniaxial
stress along ``s`` is the uniaxial anisotropy ``(3/2) λs σ`` along it, easy for ``λs σ >
0``). With an ``elasticity`` (homogeneous and isotropic), the free strains of the
domains interact: the stresses of their incompatibility, solved in one step by the Green
operator of the cell in Fourier space (Khachaturyan's microelasticity), add their
energy and their field (:meth:`Micromagnet.stress_field`); without, they are left out.

Exact references: the coherent rotation of Stoner and Wohlfarth (a uniform cell: its
switching field ``H_K (cos^(2/3) ψ + sin^(2/3) ψ)^(−3/2)``, ``H_K = 2 K1 / μ0 Ms``); Bloch's
wall (``m3 = tanh(x / δ)``, ``δ = sqrt(A / K1)``, its energy ``4 sqrt(A K1)`` per unit
area); layers magnetized across them (``H_d = −(M − ⟨M⟩)``); the precession and the
damping of a uniform magnetization (Larmor's frequency ``γ0 H / 2π``, ``tan(θ/2)``
decaying as ``exp(−α γ0 H t / (1 + α²))``).

References: W. F. Brown, Micromagnetics (1963); A. Aharoni, Introduction to the Theory
of Ferromagnetism (1996); E. C. Stoner, E. P. Wohlfarth, Phil. Trans. R. Soc. A 240
(1948) 599; L. Exl, S. Bance, F. Reichel, T. Schrefl, H. P. Stimming, N. J. Mauser,
J. Appl. Phys. 115 (2014) 17D118; A. Vansteenkiste, J. Leliaert, M. Dvornik, M. Helsen,
F. Garcia-Sanchez, B. Van Waeyenberge, AIP Advances 4 (2014) 107133; R. Becker,
W. Döring, Ferromagnetismus (1939); S. Chikazumi, Physics of Ferromagnetism (1997); A. G.
Khachaturyan, Theory of Structural Transformations in Solids (1983).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft

from morphogen import settings
from morphogen._utils import as_number
from morphogen.homogenization.magnetics import MU0
from morphogen.stopping import checkpoint
from morphogen.units import SYMBOLS, known_unit, length_unit, unit_of

#: The gyromagnetic ratio of the electron times μ0 (m/(A s))
GAMMA0 = 2.211e5
#: Boltzmann's constant (J/K)
BOLTZMANN = 1.380649e-23
#: The laws of the magnetocrystalline anisotropy
ANISOTROPIES = ("uniaxial", "cubic")
#: ``2 tan(1/2)``: the step of the relaxation that turns a moment by one radian
_TURN = 2.0 * math.tan(0.5)
#: The components of a symmetric tensor in Voigt's order (11, 22, 33, 23, 31, 12)
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


@dataclass(frozen=True)
class Ferromagnet:
    """A ferromagnetic phase: its ``saturation`` magnetization ``Ms`` (A/m), its
    ``exchange`` stiffness ``A`` (J/m), its ``anisotropy`` constant ``K1`` (J/m³; negative
    for a cubic phase whose easy axes are the diagonals) and the ``law`` of its anisotropy
    (:data:`ANISOTROPIES`), along the axes of the crystal of each grain; its
    ``magnetostriction`` ``(λ100, λ111)`` (one number: an isotropic ``λs``; zero by
    default), the free strains of its magnetization along the axes of the crystal."""

    saturation: float
    exchange: float
    anisotropy: float = 0.0
    law: str = "uniaxial"
    magnetostriction: tuple = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.saturation) and self.saturation > 0):
            raise ValueError("Ferromagnet.saturation: a positive magnetization (A/m)")
        if not (math.isfinite(self.exchange) and self.exchange >= 0):
            raise ValueError("Ferromagnet.exchange: a stiffness of zero or more (J/m)")
        if not math.isfinite(self.anisotropy):
            raise ValueError("Ferromagnet.anisotropy: a finite constant (J/m^3)")
        if self.law not in ANISOTROPIES:
            raise ValueError(f"Ferromagnet.law: one of {ANISOTROPIES}")
        values = np.atleast_1d(np.asarray(self.magnetostriction, dtype=float)).ravel()
        if values.size == 1:
            values = np.repeat(values, 2)
        if values.size != 2 or not np.all(np.isfinite(values)):
            raise ValueError("Ferromagnet.magnetostriction: λs, or (λ100, λ111)")
        object.__setattr__(self, "magnetostriction", (float(values[0]), float(values[1])))

    @property
    def magnetostrictive(self) -> bool:
        return any(v != 0.0 for v in self.magnetostriction)

    @property
    def polycrystal_magnetostriction(self) -> float:
        """``λs = (2 λ100 + 3 λ111) / 5``: the magnetostriction along the field of a
        saturated polycrystal of random orientations (the average over the sphere)."""
        lam100, lam111 = self.magnetostriction
        return 0.4 * lam100 + 0.6 * lam111

    @classmethod
    def from_config(cls, spec) -> Ferromagnet:
        """A :class:`Ferromagnet`, or the mapping of its ``saturation``, ``exchange``,
        ``anisotropy`` and ``law`` (SI units: A/m, J/m, J/m³)."""
        if isinstance(spec, Ferromagnet):
            return spec
        if not isinstance(spec, dict):
            raise ValueError("ferromagnet: a mapping of saturation, exchange, anisotropy, law")
        unknown = sorted(set(spec) - {"saturation", "exchange", "anisotropy", "law",
                                      "magnetostriction"})  # fmt: skip
        if unknown:
            raise ValueError(f"ferromagnet: unknown keys {unknown}; allowed: saturation, "
                             "exchange, anisotropy, law, magnetostriction")  # fmt: skip
        missing = [k for k in ("saturation", "exchange") if k not in spec]
        if missing:
            raise ValueError(f"ferromagnet: give its {' and '.join(missing)} (SI units)")
        try:
            values = {k: float(spec[k]) for k in ("saturation", "exchange", "anisotropy")
                      if k in spec}  # fmt: skip
        except (TypeError, ValueError):
            raise ValueError("ferromagnet: saturation, exchange and anisotropy are numbers "
                             "(A/m, J/m, J/m^3)") from None  # fmt: skip
        lam = spec.get("magnetostriction", 0.0)
        try:
            lam = tuple(float(v) for v in np.atleast_1d(np.asarray(lam, dtype=float)))
        except (TypeError, ValueError):
            raise ValueError("ferromagnet.magnetostriction: λs, or [λ100, λ111]") from None
        if len(lam) not in (1, 2):
            raise ValueError("ferromagnet.magnetostriction: λs, or [λ100, λ111]")
        return cls(**values, law=str(spec.get("law", "uniaxial")), magnetostriction=lam)

    def to_config(self) -> dict:
        out = {"saturation": self.saturation, "exchange": self.exchange}
        if self.anisotropy:
            out["anisotropy"] = self.anisotropy
        if self.law != "uniaxial":
            out["law"] = self.law
        if self.magnetostrictive:
            lam100, lam111 = self.magnetostriction
            out["magnetostriction"] = lam100 if lam100 == lam111 else [lam100, lam111]
        return out

    @property
    def exchange_length(self) -> float:
        """``sqrt(2 A / μ0 Ms²)``: the voxels must be finer than it."""
        return math.sqrt(2.0 * self.exchange / (MU0 * self.saturation**2))

    @property
    def anisotropy_field(self) -> float:
        """``H_K = 2 |K1| / μ0 Ms``: the switching field of a uniaxial single domain along
        its easy axis."""
        return 2.0 * abs(self.anisotropy) / (MU0 * self.saturation)

    @property
    def wall_width(self) -> float:
        """``δ = sqrt(A / |K1|)`` of Bloch's wall (``m3 = tanh(x / δ)``; inf without
        anisotropy)."""
        return math.sqrt(self.exchange / abs(self.anisotropy)) if self.anisotropy else math.inf

    @property
    def wall_energy(self) -> float:
        """``4 sqrt(A |K1|)``: the energy of a unit area of Bloch's wall (J/m²)."""
        return 4.0 * math.sqrt(self.exchange * abs(self.anisotropy))


def _shift(a: np.ndarray, step: int, axis: int) -> np.ndarray:
    return np.roll(a, step, axis=axis)


class Micromagnet:
    """The micromagnetic problem of a voxel image (periodic): the ferromagnetic phases of
    ``magnets`` (phase -> :class:`Ferromagnet`; the other phases are not magnetic), the
    orientations of the crystals of its ``grains`` (a label image and the Bunge angles of
    each label; none: the axes of the sample), the exchange ``coupling`` between two grains
    (a fraction of that inside a grain) and the ``demagnetizing`` tensor of the specimen
    (3 numbers, its diagonal, or 3 x 3; zero by default: an infinite medium); without
    ``dipolar``, the voxels do not act on each other by their magnetostatic field (only
    the mean field of the specimen remains: independent particles, or macrospins). The
    label image of the grains may be an array or a :class:`~morphogen.image.VoxelImage`.
    ``stress``: a uniform applied stress (Pa; 3 x 3, or its six components 11, 22, 33,
    23, 31, 12), on the magnetostrictive phases (:meth:`set_stress`); ``elasticity``: the
    homogeneous isotropic elasticity of the cell (``(young, poisson)``, Pa), by which the
    free strains of the domains interact (:meth:`set_elasticity`)."""

    def __init__(self, image, magnets: dict, *, grains=None, orientations=None,
                 coupling: float = 1.0, demagnetizing=None, dipolar: bool = True,
                 vacuum: float = MU0, stress=None, elasticity=None) -> None:  # fmt: skip
        from morphogen.orientations import euler_to_matrix

        phase = np.asarray(image.data)
        if phase.dtype.kind not in "iub":
            raise ValueError("micromagnetics: an image of phases, not of partial volumes")
        self.shape = tuple(int(n) for n in phase.shape)
        self.spacing = np.asarray(image.spacing, dtype=float).reshape(3)
        self.vacuum = float(vacuum)
        self.dipolar = bool(dipolar)
        self.coupling = float(coupling)
        if not 0.0 <= self.coupling <= 1.0:
            raise ValueError("coupling: the share of the exchange between grains, 0 to 1")
        unknown = [p for p in magnets if not isinstance(magnets[p], Ferromagnet)]
        if unknown:
            raise ValueError(f"magnets: Ferromagnet of each magnetic phase, not of {unknown}")
        ms = np.zeros(self.shape)
        exchange = np.zeros(self.shape)
        k1 = np.zeros(self.shape)
        cubic = np.zeros(self.shape, dtype=bool)
        lam100, lam111 = np.zeros(self.shape), np.zeros(self.shape)
        for p, magnet in magnets.items():
            inside = phase == int(p)
            ms[inside] = magnet.saturation
            exchange[inside] = magnet.exchange
            k1[inside] = magnet.anisotropy
            cubic[inside] = magnet.law == "cubic"
            lam100[inside], lam111[inside] = magnet.magnetostriction
        self.magnetic = ms > 0
        if not self.magnetic.any():
            raise ValueError("micromagnetics: no voxel of a ferromagnetic phase")
        self.ms, self.k1, self.cubic = ms, k1, cubic
        # the frames of the crystals: rows the axes of the crystal in those of the sample
        frames = np.broadcast_to(np.eye(3), (*self.shape, 3, 3)).copy()
        labels = None
        if grains is not None and orientations is not None:
            labels = np.asarray(getattr(grains, "data", grains), dtype=np.int64)
            labels = labels.reshape(self.shape)
            g = euler_to_matrix(np.asarray(orientations, dtype=float).reshape(-1, 3))
            frames = g[np.clip(labels, 0, len(g) - 1)]
        self.frames = frames
        # the exchange of each voxel with its neighbour at +1 along each axis (J/m), its
        # harmonic mean, a share between grains, none with a voxel that is not magnetic
        self.links = []
        for axis in range(3):
            other = _shift(exchange, -1, axis)
            both = (exchange > 0) & (other > 0)
            mean = np.where(both, 2.0 * exchange * other / np.where(both, exchange + other,
                                                                     1.0), 0.0)  # fmt: skip
            if labels is not None and self.coupling < 1.0:
                across = labels != _shift(labels, -1, axis)
                mean = np.where(across, self.coupling * mean, mean)
            self.links.append(mean)
        n = np.zeros((3, 3)) if demagnetizing is None else np.asarray(demagnetizing, float)
        self.demagnetizing = np.diag(n) if n.ndim == 1 else n.reshape(3, 3)
        lengths = self.spacing * np.array(self.shape)
        k = [2.0 * np.pi * np.fft.fftfreq(n_, d=1.0) / (h * 1.0) for n_, h in
             zip(self.shape[:2], self.spacing[:2], strict=True)]  # fmt: skip
        k.append(2.0 * np.pi * np.fft.rfftfreq(self.shape[2], d=1.0) / self.spacing[2])
        kx, ky, kz = np.meshgrid(*k, indexing="ij")
        self._k = np.stack([kx, ky, kz])
        k2 = kx**2 + ky**2 + kz**2
        k2[0, 0, 0] = 1.0
        self._k2 = k2
        # the wave vectors of the Green operator of elasticity: the Nyquist component of a
        # mode that has another component is set to zero (the conjugate of that mode
        # reads it with the other sign), the modes of Nyquist components alone kept
        nyquist = [np.zeros(len(v), dtype=bool) for v in k]
        for axis, n_ in enumerate(self.shape):
            if n_ % 2 == 0:
                nyquist[axis][n_ // 2] = True
        flags = np.meshgrid(*nyquist, indexing="ij")
        others = np.zeros(kx.shape, dtype=bool)
        for flag, component in zip(flags, (kx, ky, kz), strict=True):
            others |= (component != 0.0) & ~flag
        mixed = (flags[0] | flags[1] | flags[2]) & others
        self._kg = np.stack([np.where(flag & mixed, 0.0, c)
                             for flag, c in zip(flags, (kx, ky, kz), strict=True)])  # fmt: skip
        kg2 = np.sum(self._kg**2, axis=0)
        kg2[0, 0, 0] = 1.0
        self._kg2 = kg2
        self.volume = float(np.prod(lengths))
        self.voxel = float(np.prod(self.spacing))
        # constant arrays of the fields: the links with the neighbours at -1 over h², the
        # factors of the exchange and of the anisotropy, the easy axes of uniaxial voxels
        self._forward = [(self.links[a] / self.spacing[a] ** 2)[..., None] for a in range(3)]
        self._backward = [_shift(f, 1, a) for a, f in enumerate(self._forward)]
        safe = np.where(self.magnetic, self.ms, 1.0)
        self._exchange_scale = (2.0 / (self.vacuum * safe) * self.magnetic)[..., None]
        self._anisotropy_scale = 2.0 * self.k1 / (self.vacuum * safe) * self.magnetic
        self._any_cubic = bool(np.any(self.cubic & (self.k1 != 0.0)))
        self._easy = np.ascontiguousarray(self.frames[..., 2, :])
        # the magnetostriction of the voxels: λ100, λ111, and whether the free strains of
        # every voxel are isotropic (λ100 = λ111: no need of the axes of the crystals)
        self.lam100, self.lam111 = lam100 * self.magnetic, lam111 * self.magnetic
        self.magnetostrictive = bool(np.any(self.lam100) or np.any(self.lam111))
        self._isotropic = bool(np.allclose(self.lam100, self.lam111, rtol=0.0, atol=0.0))
        self._elastic_scale = (3.0 / (self.vacuum * safe) * self.magnetic)[..., None]
        self._elastic = None
        self.set_stress(stress)
        self.set_elasticity(elasticity)

    def set_stress(self, stress) -> None:
        """The uniform applied ``stress`` (Pa; 3 x 3, or its six components 11, 22, 33,
        23, 31, 12; None: none): the magnetoelastic energy ``−σ : ε*(m)`` of the
        magnetostrictive voxels and its field."""
        if stress is None:
            sigma = np.zeros((3, 3))
        else:
            sigma = np.asarray(stress, dtype=float)
            if sigma.shape == (6,):
                v = sigma
                sigma = np.array([[v[0], v[5], v[4]], [v[5], v[1], v[3]], [v[4], v[3], v[2]]])
            if sigma.shape != (3, 3) or not np.all(np.isfinite(sigma)):
                raise ValueError("stress: a 3 x 3 tensor or its six components (Pa)")
            if not np.allclose(sigma, sigma.T, rtol=1e-12, atol=0.0):
                raise ValueError("stress: a symmetric tensor")
        self.stress = sigma
        self._update_coupling()

    def set_elasticity(self, elasticity) -> None:
        """The elasticity of the cell, homogeneous and isotropic (``(young, poisson)``, Pa;
        None: none, the free strains of the voxels free of each other): the free strains
        of the domains then interact by the stresses of their incompatibility, solved in
        one step by the Green operator of the cell in Fourier space (Khachaturyan's
        microelasticity: :meth:`stress_field`), their energy and their field added."""
        if elasticity is None:
            self._elastic = None
        else:
            try:
                young, poisson = (float(v) for v in elasticity)
            except (TypeError, ValueError):
                raise ValueError("elasticity: (young, poisson), Pa") from None
            if not (math.isfinite(young) and young > 0.0 and -1.0 < poisson < 0.5):
                raise ValueError("elasticity: a positive young (Pa) and a poisson in (-1, 0.5)")
            lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
            self._elastic = (lame, young / (2.0 * (1.0 + poisson)))
        self._update_coupling()

    def _update_coupling(self) -> None:
        stressed = bool(np.any(self.stress))
        self._stressed = self.magnetostrictive and (stressed or self._elastic is not None)
        self._stress_crystal = None
        if self._stressed and stressed and not self._isotropic and self._elastic is None:
            self._stress_crystal = np.einsum("...ia,ab,...jb->...ij", self.frames, self.stress,
                                             self.frames)  # fmt: skip

    def _stiffness(self, strain: np.ndarray) -> np.ndarray:
        """``C : ε`` of the homogeneous isotropic elasticity (... x 3 x 3)."""
        lame, mu = self._elastic
        trace = np.einsum("...ii->...", strain)
        return lame * trace[..., None, None] * np.eye(3) + 2.0 * mu * strain

    def _compliance(self, stress: np.ndarray) -> np.ndarray:
        """``C⁻¹ : σ`` (... x 3 x 3)."""
        lame, mu = self._elastic
        trace = np.einsum("...ii->...", stress)
        return (stress - lame / (3.0 * lame + 2.0 * mu) * trace[..., None, None]
                * np.eye(3)) / (2.0 * mu)  # fmt: skip

    def stress_field(self, m: np.ndarray) -> np.ndarray:
        """The stress in each voxel in the state ``m`` (shape + (3, 3), Pa): the applied
        stress, and with an :meth:`elasticity <set_elasticity>` the stresses of the
        incompatibility of the free strains ``ε*`` of the domains, their mean zero. The
        strain ``ε̄ + sym ∇u``, ``ε̄ = ⟨ε*⟩ + C⁻¹ : σ_a``, balances ``div C : (ε − ε*) = 0``
        exactly: in Fourier space ``û = −i K⁻¹ (σ̂* · k)``, ``K = μ |k|² I + (λ + μ) k ⊗ k``
        the acoustic tensor and ``σ* = C : ε*``."""
        applied = np.broadcast_to(self.stress, (*self.shape, 3, 3))
        if self._elastic is None or not self.magnetostrictive:
            return applied.copy()
        lame, mu = self._elastic
        free = self.free_strain(m)
        eigen = self._stiffness(free)
        workers = settings.workers()
        spectrum = sfft.rfftn(np.stack([eigen[..., a, b] for a, b in _VOIGT_PAIRS]),
                              axes=(1, 2, 3), workers=workers)  # fmt: skip
        s11, s22, s33, s23, s31, s12 = spectrum
        k1, k2, k3 = self._kg
        traction = np.stack([s11 * k1 + s12 * k2 + s31 * k3, s12 * k1 + s22 * k2 + s23 * k3,
                             s31 * k1 + s23 * k2 + s33 * k3])  # (σ̂* · k)  # fmt: skip
        along = (k1 * traction[0] + k2 * traction[1] + k3 * traction[2]) / self._kg2
        v = (traction - (lame + mu) / (lame + 2.0 * mu) * self._kg * along[None]) / (
            mu * self._kg2)[None]  # fmt: skip
        v[:, 0, 0, 0] = 0.0
        shears = [0.5 * (k2 * v[2] + k3 * v[1]), 0.5 * (k3 * v[0] + k1 * v[2]),
                  0.5 * (k1 * v[1] + k2 * v[0])]  # fmt: skip
        components = np.stack([k1 * v[0], k2 * v[1], k3 * v[2], *shears])
        fluctuation = sfft.irfftn(components, s=self.shape, axes=(1, 2, 3), workers=workers)
        strain = np.empty((*self.shape, 3, 3))
        for c, (a, b) in enumerate(_VOIGT_PAIRS):
            strain[..., a, b] = strain[..., b, a] = fluctuation[c]
        mean = free.reshape(-1, 3, 3).mean(axis=0) + self._compliance(self.stress)
        return self._stiffness(strain + mean - free)

    # -- the fields ----------------------------------------------------------------------

    def demag_field(self, m: np.ndarray) -> np.ndarray:
        """The demagnetizing field of the magnetization ``Ms m`` (shape + (3,), A/m)."""
        magnetization = m * self.ms[..., None]
        mean = magnetization.reshape(-1, 3).mean(axis=0)
        if not self.dipolar:  # (the mean field of the specimen alone)
            return np.broadcast_to(-(self.demagnetizing @ mean), m.shape).copy()
        workers = settings.workers()
        spectrum = sfft.rfftn(magnetization, axes=(0, 1, 2), workers=workers)
        dot = np.einsum("i...,...i->...", self._k, spectrum)
        field_k = -self._k * (dot / self._k2)[None]
        field_k[:, 0, 0, 0] = 0.0
        out = sfft.irfftn(field_k, s=self.shape, axes=(1, 2, 3), workers=workers)
        return np.moveaxis(out, 0, -1) - self.demagnetizing @ mean

    def exchange_field(self, m: np.ndarray) -> np.ndarray:
        """``(2 / μ0 Ms) div(A grad m)`` on the voxels (A/m)."""
        acc = np.zeros_like(m)
        for axis in range(3):
            forward, backward = self._forward[axis], self._backward[axis]
            acc += forward * _shift(m, -1, axis)  # (the neighbour at +1)
            acc += backward * _shift(m, 1, axis)  # (the one at -1)
            acc -= (forward + backward) * m
        return acc * self._exchange_scale

    def anisotropy_field(self, m: np.ndarray) -> np.ndarray:
        """``−(1 / μ0 Ms) ∂f_K/∂m`` (A/m)."""
        along = np.einsum("...i,...i->...", self._easy, m)  # (m·u, u the easy axis)
        if not self._any_cubic:  # uniaxial: (2 K1 / μ0 Ms) (m·u) u
            return (self._anisotropy_scale * along)[..., None] * self._easy
        local = np.einsum("...ij,...j->...i", self.frames, m)  # in the axes of the crystal
        scale = self._anisotropy_scale[..., None]
        uni = np.zeros_like(local)
        uni[..., 2] = local[..., 2]
        sq = local**2
        cub = -local * (sq.sum(axis=-1, keepdims=True) - sq)
        h_local = scale * np.where(self.cubic[..., None], cub, uni)
        return np.einsum("...ji,...j->...i", self.frames, h_local)

    def magnetoelastic_field(self, m: np.ndarray, stress=None) -> np.ndarray:
        """``(1 / μ0 Ms) σ : ∂ε*(m)/∂m`` of the stress (A/m; by default the applied stress,
        or the stress field of the voxels with an elasticity, :meth:`stress_field`): in
        the axes of the crystal ``(3 / μ0 Ms) [λ111 σ·α + (λ100 − λ111) diag(σ) α]``, ``(3
        λs / μ0 Ms) σ·m`` for isotropic magnetostriction."""
        if not self._stressed:
            return np.zeros_like(m)
        if stress is None and self._elastic is not None:
            stress = self.stress_field(m)
        if stress is None and self._stress_crystal is None and self._isotropic:
            return self._elastic_scale * self.lam100[..., None] * (m @ self.stress)
        sigma = np.broadcast_to(self.stress if stress is None else stress, (*self.shape, 3, 3))
        if self._isotropic:  # λ100 = λ111
            return self._elastic_scale * self.lam100[..., None] * np.einsum(
                "...ij,...j->...i", sigma, m)  # fmt: skip
        local = np.einsum("...ij,...j->...i", self.frames, m)
        if stress is None and self._stress_crystal is not None:
            sigma = self._stress_crystal
        else:  # (the stress in the axes of each crystal)
            sigma = np.einsum("...ia,...ab,...jb->...ij", self.frames, sigma, self.frames)
        h = self.lam111[..., None] * np.einsum("...ij,...j->...i", sigma, local)
        h += (self.lam100 - self.lam111)[..., None] * np.einsum("...ii->...i", sigma) * local
        return np.einsum("...ji,...j->...i", self.frames, self._elastic_scale * h)

    def free_strain(self, m: np.ndarray) -> np.ndarray:
        """The free magnetostrictive strain of each voxel (shape + (3, 3), in the axes of
        the sample; zero where it is not magnetostrictive): in the axes of the crystal
        ``ε*_ii = (3/2) λ100 (α_i² − 1/3)``, ``ε*_ij = (3/2) λ111 α_i α_j``."""
        if self._isotropic:
            outer = m[..., :, None] * m[..., None, :] - np.eye(3) / 3.0
            return 1.5 * self.lam100[..., None, None] * outer * self.magnetic[..., None, None]
        local = np.einsum("...ij,...j->...i", self.frames, m)
        lam100, lam111 = self.lam100[..., None, None], self.lam111[..., None, None]
        strain = 1.5 * lam111 * local[..., :, None] * local[..., None, :]
        diagonal = 1.5 * (lam100[..., 0] - lam111[..., 0]) * local**2 - 0.5 * lam100[..., 0]
        strain += diagonal[..., :, None] * np.eye(3)
        return np.einsum("...ki,...kl,...lj->...ij", self.frames, strain, self.frames)

    def strain(self, m: np.ndarray) -> np.ndarray:
        """The magnetostrictive strain of the cell in the state ``m``: the mean of the free
        strains of its voxels (3 x 3; exact for a cell of uniform elasticity, whose mean
        stress vanishes, and an estimate otherwise)."""
        if not self.magnetostrictive:
            return np.zeros((3, 3))
        return self.free_strain(m).reshape(-1, 3, 3).mean(axis=0)

    def field(self, m: np.ndarray, applied) -> np.ndarray:
        """The effective field ``H_eff`` of the magnetization ``m`` in the ``applied`` field
        (3 components, A/m), on the magnetic voxels (zero elsewhere)."""
        h = (self.exchange_field(m) + self.anisotropy_field(m) + self.demag_field(m)
             + np.asarray(applied, dtype=float))  # fmt: skip
        if self._stressed:
            h = h + self.magnetoelastic_field(m)
        return h * self.magnetic[..., None]

    def energies(self, m: np.ndarray, applied) -> dict[str, float]:
        """The energies of the cell (J): ``exchange``, ``anisotropy``, ``zeeman``,
        ``demagnetizing``, ``magnetoelastic`` (of the applied stress; with an elasticity,
        the Gibbs energy of the stresses of the free strains, ``½ ∫ σ : C⁻¹ : σ − V σ_a :
        ε̄``) and their ``total``; and their densities per unit volume (J/m³,
        ``*_density``)."""
        mu0 = self.vacuum
        weight = self.ms[..., None] * self.voxel
        out = {
            "exchange": float(-0.5 * mu0 * np.sum(weight * m * self.exchange_field(m))),
            "zeeman": float(-mu0 * np.sum(weight * m * np.asarray(applied, dtype=float))),
            "demagnetizing": float(-0.5 * mu0 * np.sum(weight * m * self.demag_field(m))),
        }
        local = np.einsum("...ij,...j->...i", self.frames, m)
        sq = local**2
        uni = 1.0 - sq[..., 2]
        cub = sq[..., 0] * sq[..., 1] + sq[..., 1] * sq[..., 2] + sq[..., 2] * sq[..., 0]
        density = self.k1 * np.where(self.cubic, cub, uni) * self.magnetic
        out["anisotropy"] = float(np.sum(density) * self.voxel)
        out["magnetoelastic"] = 0.0
        if self._stressed and self._elastic is None:  # −σ : ε*(m)
            strain = self.free_strain(m)
            out["magnetoelastic"] = float(-np.sum(strain * self.stress) * self.voxel)
        elif self._stressed:  # ½ σ : C⁻¹ : σ − σ_a : ε̄ (Gibbs, the applied stress held)
            sigma = self.stress_field(m)
            mean = (self.free_strain(m).reshape(-1, 3, 3).mean(axis=0)
                    + self._compliance(self.stress))  # fmt: skip
            elastic = 0.5 * np.sum(sigma * self._compliance(sigma)) * self.voxel
            out["magnetoelastic"] = float(elastic - np.sum(self.stress * mean) * self.volume)
        out["total"] = sum(out[k] for k in ("exchange", "anisotropy", "zeeman", "demagnetizing",
                                            "magnetoelastic"))  # fmt: skip
        out.update({f"{k}_density": v / self.volume for k, v in list(out.items())})
        return out

    def mean(self, m: np.ndarray) -> np.ndarray:
        """The mean magnetization ``⟨M⟩`` of the cell (A/m)."""
        return (m * self.ms[..., None]).reshape(-1, 3).mean(axis=0)

    # -- the states ----------------------------------------------------------------------

    def initial(self, kind="random", seed=None) -> np.ndarray:
        """A first state: ``random`` (a direction drawn at each voxel), a direction (3
        numbers: uniform), or an array of the shape of the image and 3."""
        if isinstance(kind, str):
            if kind != "random":
                raise ValueError("initial: 'random', a direction or an array")
            rng = np.random.default_rng(seed)
            m = rng.normal(size=(*self.shape, 3))
        else:
            m = np.asarray(kind, dtype=float)
            m = np.broadcast_to(m, (*self.shape, 3)).copy()
        return self._normalized(m)

    def _normalized(self, m: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(m, axis=-1, keepdims=True)
        out = m / np.where(norm > 0, norm, 1.0)
        out[~self.magnetic] = 0.0
        return out

    def torque(self, m: np.ndarray, h: np.ndarray) -> float:
        """The largest ``|m × H_eff|`` over the voxels, relative to the largest ``Ms``."""
        largest = float(np.sqrt(np.max(np.sum(np.cross(m, h) ** 2, axis=-1))))
        return largest / float(self.ms.max())

    def relax(self, m, applied, *, tol: float = 1e-5, maxiter: int = 20000):
        """The state of least energy near ``m`` in the ``applied`` field: the damping alone
        (the steepest descent on the sphere) by the steps of Barzilai and Borwein (Exl et
        al. 2014), each step ``m ← [(1 − τ²|m×H|²/4) m + τ (m×H)×m] / (1 + τ²|m×H|²/4)``
        (which keeps ``|m| = 1``; ``τ`` such that no moment turns by more than a radian),
        until the torque is ``tol`` times the largest ``Ms``.
        Returns the state and the number of iterations."""
        m = self._normalized(np.array(m, dtype=float))
        h = self.field(m, applied)
        tau = 1e-2 / max(float(np.max(np.abs(h))), 1e-30)
        previous = None
        for iteration in range(1, int(maxiter) + 1):
            if iteration % 50 == 0:
                checkpoint()
            d = h - np.einsum("...i,...i->...", m, h)[..., None] * m  # (m × H) × m
            dd = np.einsum("...i,...i->...", d, d)  # |d|² = |m × H|² (|m| = 1)
            largest = float(np.sqrt(np.max(dd)))
            if largest / float(self.ms.max()) <= tol:
                return m, iteration - 1
            if previous is not None:
                s = m - previous[0]
                y = previous[1] - d  # the change of the gradient (−d)
                sy = float(np.sum(s * y))
                if sy > 0:
                    tau = float(np.sum(s * s)) / sy if iteration % 2 else sy / float(
                        np.sum(y * y))  # fmt: skip
                tau = min(max(tau, 1e-6 / float(self.ms.max())), 1e3 / float(self.ms.max()))
            previous = (m, d)
            # no voxel turned by more than a radian in a step: the long steps of Barzilai
            # and Borwein would flip the moments of stiff spots (the cores of vortices, the
            # defects of a random state) back and forth
            step = min(tau, _TURN / max(largest, 1e-300))
            c2 = (0.25 * step**2) * dd[..., None]
            # (|m| = 1 in exact arithmetic; normalized against the rounding, which the
            # stiff exchange of fine voxels would amplify)
            m = self._normalized(((1.0 - c2) * m + step * d) / (1.0 + c2))
            h = self.field(m, applied)
        raise RuntimeError(f"micromagnetics: no equilibrium after {maxiter} iterations "
                           f"(torque {self.torque(m, h):.3g}); refine the voxels below the "
                           "exchange length, start from a uniform state, or raise "
                           "maxiter")  # fmt: skip

    def llg(self, m, applied, duration: float, *, damping: float = 0.02,
            gamma: float = GAMMA0, tol: float = 1e-5, frames: int = 0,
            max_steps: int = 200000, temperature: float = 0.0, step: float | None = None,
            seed=None):  # fmt: skip
        """The Landau-Lifshitz-Gilbert dynamics of ``m`` in the ``applied`` field (a
        constant, or a function of time) over ``duration`` (s), with the ``damping`` α:
        explicit adaptive steps of Bogacki and Shampine (the largest change of ``m`` in a
        step kept to ``tol``), ``m`` normalized at each step. At a ``temperature`` (K), the
        stochastic equation of Brown: a thermal field ``η sqrt(2 α k_B T / (γ0 μ0 Ms V
        Δt))`` in each voxel (``η`` normal, independent from voxel to voxel and from step
        to step; ``V`` the volume of the voxel), by the steps ``step`` (Δt; by default a
        turn of 0.01 in the largest initial field and of 0.05 (rms) by the fluctuations:
        a bias of the averages near half a percent) of the scheme of Heun
        (Stratonovich's calculus, whose equilibrium is Boltzmann's), ``seed`` that of
        the noise. :class:`Dynamics`: the times, the mean magnetization
        at each step, and ``frames`` states at even times."""
        field_of = applied if callable(applied) else (lambda t: applied)
        m = self._normalized(np.array(m, dtype=float))
        factor = gamma / (1.0 + damping**2)
        if temperature < 0.0:
            raise ValueError("llg: a temperature of zero or more (K)")
        if temperature > 0.0:
            return self._thermal(m, field_of, duration, damping, gamma, temperature, step,
                                 frames, max_steps, seed)  # fmt: skip

        def rate(t, state):
            h = self.field(state, field_of(t))
            mxh = np.cross(state, h)
            return -factor * (mxh + damping * np.cross(state, mxh)) * self.magnetic[..., None]

        t = 0.0
        times, means, kept, kept_times = [0.0], [self.mean(m)], [], []
        marks = list(np.linspace(0.0, duration, int(frames))) if frames else []
        if marks and marks[0] <= 0.0:
            kept.append(m.copy())
            kept_times.append(0.0)
            marks.pop(0)
        k1 = rate(t, m)
        dt = tol / max(float(np.max(np.abs(k1))), 1e-30)  # a change of m of tol
        for taken in range(int(max_steps)):
            if t >= duration * (1.0 - 1e-12):
                break
            if taken % 100 == 0:
                checkpoint()
            dt = min(dt, duration - t)
            k2 = rate(t + 0.5 * dt, m + 0.5 * dt * k1)
            k3 = rate(t + 0.75 * dt, m + 0.75 * dt * k2)
            new = m + dt * (2.0 * k1 + 3.0 * k2 + 4.0 * k3) / 9.0
            k4 = rate(t + dt, new)
            error = dt * (-5.0 * k1 / 72.0 + k2 / 12.0 + k3 / 9.0 - k4 / 8.0)
            err = float(np.max(np.abs(error)))
            if err <= tol:
                t += dt
                m = self._normalized(new)
                k1 = rate(t, m)  # (first same as last, after the normalization)
                times.append(t)
                means.append(self.mean(m))
                while marks and t >= marks[0] - 1e-15 * duration:
                    kept.append(m.copy())
                    kept_times.append(t)
                    marks.pop(0)
            dt *= min(5.0, max(0.2, 0.9 * (tol / max(err, 1e-300)) ** (1.0 / 3.0)))
        else:
            raise RuntimeError(f"llg: {max_steps} steps before the end of the time")
        return Dynamics(np.array(times), np.array(means), m, np.array(kept_times),
                        kept)  # fmt: skip

    def _thermal(self, m, field_of, duration, damping, gamma, temperature, step, frames,
                 max_steps, seed):  # fmt: skip
        """The stochastic Landau-Lifshitz-Gilbert equation by the steps of Heun (the same
        thermal field in the predictor and the corrector), ``m`` normalized at each."""
        if damping <= 0.0:
            raise ValueError("llg: a positive damping at a temperature (the fluctuations "
                             "and the dissipation go together)")  # fmt: skip
        factor = gamma / (1.0 + damping**2)
        safe = np.where(self.magnetic, self.ms, 1.0)
        if step is None:  # a turn of 0.01 in the field, 0.05 (rms) by the fluctuations
            h = self.field(m, field_of(0.0))
            top = float(np.max(np.linalg.norm(h, axis=-1)))
            thermal = BOLTZMANN * temperature / (self.vacuum * float(safe.min()) * self.voxel)
            step = min(0.01 / (factor * max(top, 1e-30)),
                       0.05**2 * gamma / (2.0 * damping * factor**2 * thermal))  # fmt: skip
        dt = float(step)
        if not (np.isfinite(dt) and dt > 0.0):
            raise ValueError("llg: a positive time step")
        count = int(np.ceil(duration / dt - 1e-9))
        if count > int(max_steps):
            raise RuntimeError(f"llg: {count} steps of {dt:.3g} s, more than {max_steps}")
        dt = duration / max(count, 1)
        sigma = np.sqrt(2.0 * damping * BOLTZMANN * temperature
                        / (gamma * self.vacuum * safe * self.voxel * dt))  # fmt: skip
        sigma = (sigma * self.magnetic)[..., None]
        rng = np.random.default_rng(seed)

        def rate(t, state, thermal):
            h = self.field(state, field_of(t)) + thermal
            mxh = np.cross(state, h)
            return -factor * (mxh + damping * np.cross(state, mxh)) * self.magnetic[..., None]

        times, means = [0.0], [self.mean(m)]
        marks = list(np.linspace(0.0, duration, int(frames))) if frames else []
        kept, kept_times = [], []
        if marks and marks[0] <= 0.0:
            kept.append(m.copy())
            kept_times.append(0.0)
            marks.pop(0)
        t = 0.0
        for k in range(count):
            if k % 100 == 0:
                checkpoint()
            thermal = sigma * rng.standard_normal(m.shape)
            k1 = rate(t, m, thermal)
            guess = self._normalized(m + dt * k1)
            k2 = rate(t + dt, guess, thermal)
            m = self._normalized(m + 0.5 * dt * (k1 + k2))
            t = (k + 1) * dt
            times.append(t)
            means.append(self.mean(m))
            while marks and t >= marks[0] - 1e-15 * duration:
                kept.append(m.copy())
                kept_times.append(t)
                marks.pop(0)
        return Dynamics(np.array(times), np.array(means), m, np.array(kept_times),
                        kept)  # fmt: skip


@dataclass
class Dynamics:
    """The Landau-Lifshitz-Gilbert dynamics of a cell (:meth:`Micromagnet.llg`): the
    ``times`` of its steps, the mean magnetization at each (n x 3, A/m), the ``final``
    state, and the ``states`` kept at the ``frame_times``."""

    times: np.ndarray
    means: np.ndarray
    final: np.ndarray
    frame_times: np.ndarray
    states: list = field(default_factory=list)


@dataclass
class Hysteresis:
    """A hysteresis loop of a cell (:func:`hysteresis`): the applied ``fields`` (n x 3,
    A/m), the mean magnetization at each (n x 3, A/m), the relaxation ``iterations`` and
    the ``energies`` of each state, the ``states`` kept (the magnetization of the voxels at
    the fields of ``kept``) and the saturation ``ms`` (the mean of the magnets' over the
    cell); for magnetostrictive phases, the ``strains`` of the states (n x 3 x 3,
    :meth:`Micromagnet.strain`)."""

    fields: np.ndarray
    magnetizations: np.ndarray
    iterations: np.ndarray
    energies: list
    states: list
    kept: list
    ms: float
    strains: np.ndarray | None = None

    @property
    def direction(self) -> np.ndarray:
        norms = np.linalg.norm(self.fields, axis=1)
        unit = self.fields[int(np.argmax(norms))] / max(float(norms.max()), 1e-300)
        return unit

    @property
    def along(self) -> np.ndarray:
        """The applied fields along their direction (A/m)."""
        return self.fields @ self.direction

    @property
    def magnetization(self) -> np.ndarray:
        """The mean magnetization along the field, over its saturation."""
        return (self.magnetizations @ self.direction) / self.ms

    def _crossing(self, values: np.ndarray, at: np.ndarray, branch: slice):
        v, x = values[branch], at[branch]
        for i in range(len(v) - 1):
            if v[i] == 0.0:
                return float(x[i])
            if v[i] * v[i + 1] < 0.0:
                return float(x[i] + (x[i + 1] - x[i]) * v[i] / (v[i] - v[i + 1]))
        return math.nan

    def _descending(self) -> slice:
        h = self.along
        top = int(np.argmax(h))
        low = top + int(np.argmin(h[top:]))
        return slice(top, low + 1)

    @property
    def coercivity(self) -> float:
        """The field at which the magnetization along it vanishes on the descending
        branch (its magnitude; NaN when it does not)."""
        return abs(self._crossing(self.magnetization, self.along, self._descending()))

    @property
    def remanence(self) -> float:
        """The magnetization along the field at zero field on the descending branch, over
        the saturation."""
        branch = self._descending()
        h, m = self.along[branch], self.magnetization[branch]  # (the fields decreasing)
        return float(np.interp(0.0, h[::-1], m[::-1]))

    @property
    def magnetostriction(self) -> np.ndarray | None:
        """The magnetostrictive strain along the field at each step (the butterfly
        curve; None without magnetostriction)."""
        if self.strains is None:
            return None
        d = self.direction
        return np.einsum("i,nij,j->n", d, self.strains, d)

    @property
    def magnetostriction_remanence(self) -> float:
        """The magnetostriction along the field at zero field on the descending branch."""
        lam = self.magnetostriction
        if lam is None:
            return math.nan
        branch = self._descending()
        h, v = self.along[branch], lam[branch]
        return float(np.interp(0.0, h[::-1], v[::-1]))

    def entries(self) -> dict[str, float]:
        out = {"coercivity": self.coercivity, "remanence": self.remanence}
        lam = self.magnetostriction
        if lam is not None:  # (at the first field, the largest: the saturation)
            out["magnetostriction"] = float(lam[0])
            out["magnetostriction_remanence"] = self.magnetostriction_remanence
        for k, (h, m) in enumerate(zip(self.along, self.magnetization, strict=True)):
            out[f"field_{k + 1}"] = float(h)
            out[f"magnetization_{k + 1}"] = float(m)
            if lam is not None:
                out[f"magnetostriction_{k + 1}"] = float(lam[k])
        return out

    def rows(self) -> list[dict]:
        """One row per field of the loop: the field along its direction (A/m), the
        magnetization along it over the saturation, the components of the field and of
        the mean magnetization (A/m), the iterations of the relaxation and the energy of
        the state (J); with magnetostriction, the strain along the field and its six
        components (e11, e22, e33, e23, e31, e12)."""
        out = []
        lam = self.magnetostriction
        for k, (h, m) in enumerate(zip(self.along, self.magnetization, strict=True)):
            row = {"step": k + 1, "field": float(h), "magnetization": float(m)}
            row.update({f"H{a}": float(v) for a, v in zip("xyz", self.fields[k], strict=True)})
            row.update({f"M{a}": float(v)
                        for a, v in zip("xyz", self.magnetizations[k], strict=True)})  # fmt: skip
            row["iterations"] = int(self.iterations[k])
            row["energy"] = float(self.energies[k]["total"])
            if lam is not None:
                row["magnetostriction"] = float(lam[k])
                e = self.strains[k]
                row.update({f"e{a + 1}{b + 1}": float(e[a, b]) for a, b in _VOIGT_PAIRS})
            out.append(row)
        return out

    def to_dict(self) -> dict:
        """The loop as the runs keep it: the applied ``fields`` and the mean
        ``magnetizations`` (n x 3, A/m), the ``field`` along their direction and the
        ``magnetization`` along it over the saturation, the ``iterations``, the ``states``
        kept at the fields of ``kept``, the ``rows`` of :meth:`rows` and the scalar
        :meth:`entries` (the coercive field, the remanence, the field and magnetization of
        each step; the magnetostriction at saturation, at remanence and at each step)."""
        out = {"fields": self.fields, "magnetizations": self.magnetizations,
               "iterations": self.iterations, "field": self.along,
               "magnetization": self.magnetization, "states": self.states,
               "kept": self.kept, "rows": self.rows(), **self.entries()}  # fmt: skip
        if self.strains is not None:
            out["strains"] = self.strains
        return out


def entry_names(count: int, magnetostriction: bool = False) -> tuple[str, ...]:
    """The names of the scalar entries of a hysteresis loop of ``count`` fields
    (:meth:`Hysteresis.entries`; with ``magnetostriction``, its entries too)."""
    names = ["coercivity", "remanence"]
    if magnetostriction:
        names += ["magnetostriction", "magnetostriction_remanence"]
    for k in range(1, int(count) + 1):
        names += [f"field_{k}", f"magnetization_{k}"]
        if magnetostriction:
            names.append(f"magnetostriction_{k}")
    return tuple(names)


def loop_fields(amplitude: float, steps: int = 20, direction=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The fields of a hysteresis loop: from ``amplitude`` to ``−amplitude`` and back
    along ``direction``, ``steps`` intervals each way (n x 3, A/m)."""
    unit = np.asarray(direction, dtype=float).reshape(3)
    unit = unit / np.linalg.norm(unit)
    down = np.linspace(1.0, -1.0, int(steps) + 1)
    values = np.concatenate([down, -down[1:]]) * float(amplitude)
    return values[:, None] * unit[None, :]


def hysteresis(image, magnets: dict, fields, *, grains=None, orientations=None,
               coupling: float = 1.0, demagnetizing=None, dipolar: bool = True,
               initial=None, seed=None, tol: float = 1e-5, maxiter: int = 20000, keep=None,
               vacuum: float = MU0, stress=None, elasticity=None) -> Hysteresis:  # fmt: skip
    """The hysteresis loop of a voxel image along the applied ``fields`` (n x 3, A/m;
    :func:`loop_fields`): the domains relaxed at each field from those of the field
    before (:meth:`Micromagnet.relax`), the first from ``initial`` (by default saturated
    along the first field; ``random``, a direction or an array). ``keep``: the indices of
    the fields whose states (the magnetization of the voxels) are kept (all by default
    for loops of 41 fields or fewer); ``stress``, a uniform applied stress (Pa) on the
    magnetostrictive phases, whose strain along the loop is kept, and ``elasticity`` the
    homogeneous elasticity by which their free strains interact
    (:meth:`Micromagnet.set_elasticity`). :class:`Hysteresis`."""
    cell = Micromagnet(image, magnets, grains=grains, orientations=orientations,
                       coupling=coupling, demagnetizing=demagnetizing, dipolar=dipolar,
                       vacuum=vacuum, stress=stress, elasticity=elasticity)  # fmt: skip
    fields = np.atleast_2d(np.asarray(fields, dtype=float))
    if fields.shape[1] != 3:
        raise ValueError("fields: one applied field (3 components, A/m) per row")
    first = fields[0] if initial is None else initial
    if initial is None and not np.any(first):
        first = (0.0, 0.0, 1.0)
    m = cell.initial(first, seed=seed)
    keep = list(range(len(fields))) if keep is None and len(fields) <= 41 else list(keep or [])
    means, iterations, energies, states, strains = [], [], [], [], []
    for k, h in enumerate(fields):
        m, used = cell.relax(m, h, tol=tol, maxiter=maxiter)
        means.append(cell.mean(m))
        iterations.append(used)
        energies.append(cell.energies(m, h))
        if cell.magnetostrictive:
            strains.append(cell.strain(m))
        if k in keep:
            states.append(m.copy())
    ms = float(cell.ms.mean())
    return Hysteresis(fields, np.array(means), np.array(iterations), energies, states, keep, ms,
                      np.array(strains) if strains else None)  # fmt: skip


@dataclass
class ReversalCurves:
    """The first-order reversal curves of a cell (:func:`reversal_curves`): the ``fields``
    of their grid (n, A/m along the ``direction``, from the saturation down, evenly
    spaced), the magnetization along the field over the saturation ``magnetization[k, j]``
    on the curve reversed at ``fields[k]`` and measured at ``fields[j]`` (``j ≤ k``: back
    up the grid; NaN elsewhere; ``magnetization[k, k]`` the descending branch), the domains
    at each reversal field (``states``) and the ``iterations`` of all the relaxations."""

    fields: np.ndarray
    magnetization: np.ndarray
    direction: np.ndarray
    states: list = field(default_factory=list)
    iterations: int = 0

    @property
    def step(self) -> float:
        """The spacing of the fields (A/m)."""
        return float(self.fields[0] - self.fields[1])

    @property
    def descending(self) -> np.ndarray:
        """The magnetization on the descending branch, at each field of the grid."""
        return np.diagonal(self.magnetization).copy()

    def distribution(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The FORC distribution ``ρ = −½ ∂²M/∂H_a ∂H_r`` (Mayergoyz 1986; Pike, Roberts &
        Verosub 1999), over the saturation and per (A/m)², by the mixed differences of the
        grid at the centres of its cells: ``(hc, hu, rho)``, each (n − 1) x (n − 1) over the
        cells (reversal, applied), ``hc = (H_a − H_r) / 2`` the coercive field and ``hu = (H_a
        + H_r) / 2`` the interaction field of the cell (NaN where the curves do not reach).
        Independent particles of square loops of switching field ``H_s`` put their volume
        fraction at ``(hc, hu) = (H_s, 0)``: ``Σ ρ ΔH²`` is the irreversible share of the
        magnetization."""
        m = self.magnetization
        d = self.step
        rho = -0.5 * (m[:-1, :-1] - m[1:, :-1] - m[:-1, 1:] + m[1:, 1:]) / d**2
        centres = self.fields[:-1] - 0.5 * d
        hr, ha = np.meshgrid(centres, centres, indexing="ij")
        valid = np.isfinite(rho)
        hc = np.where(valid, 0.5 * (ha - hr), np.nan)
        hu = np.where(valid, 0.5 * (ha + hr), np.nan)
        return hc, hu, rho

    def rows(self) -> list[dict]:
        """One row per point of the curves: the reversal field, the applied field (A/m)
        and the magnetization along the field over the saturation."""
        out = []
        for k, hr in enumerate(self.fields):
            for j in range(k, -1, -1):
                out.append({"reversal": float(hr), "field": float(self.fields[j]),
                            "magnetization": float(self.magnetization[k, j])})  # fmt: skip
        return out

    def distribution_rows(self) -> list[dict]:
        """One row per cell of the FORC distribution that the curves reach: its coercive
        and interaction fields (A/m) and ``rho`` (per (A/m)², over the saturation)."""
        hc, hu, rho = self.distribution()
        ok = np.isfinite(rho)
        return [{"coercive_field": float(a), "interaction_field": float(b), "rho": float(c)}
                for a, b, c in zip(hc[ok], hu[ok], rho[ok], strict=True)]  # fmt: skip

    def entries(self) -> dict[str, float]:
        """The coercive field and the remanence of the descending branch, the coercive and
        the interaction fields of the peak of the FORC distribution (A/m) and the
        irreversible share of the magnetization, ``Σ ρ ΔH²``."""
        down = self.descending
        h = self.fields
        coercivity = math.nan
        for i in range(len(h) - 1):
            a, b = down[i], down[i + 1]
            if a * b <= 0.0 and a != b:
                coercivity = abs(float(h[i] + (h[i + 1] - h[i]) * a / (a - b)))
                break
        hc, hu, rho = self.distribution()
        peak = int(np.nanargmax(rho)) if np.any(np.isfinite(rho)) else None
        return {"coercivity": coercivity,
                "remanence": float(np.interp(0.0, h[::-1], down[::-1])),
                "coercivity_peak": math.nan if peak is None else float(hc.flat[peak]),
                "interaction_peak": math.nan if peak is None else float(hu.flat[peak]),
                "irreversible": float(np.nansum(rho)) * self.step**2}  # fmt: skip

    def to_dict(self) -> dict:
        """The curves as the runs keep them: the ``fields`` of the grid and the
        ``magnetization`` of the curves, the ``rows`` of the curves and the
        ``distribution`` (:meth:`distribution_rows`), and the scalar :meth:`entries`."""
        return {"fields": self.fields, "magnetization": self.magnetization,
                "rows": self.rows(), "distribution": self.distribution_rows(),
                "states": [], "kept": [], **self.entries()}  # fmt: skip


#: The scalar results of the first-order reversal curves of the runs
#: (:meth:`ReversalCurves.entries`)
REVERSAL_ENTRIES = ("coercivity", "remanence", "coercivity_peak", "interaction_peak",
                    "irreversible")  # fmt: skip


def reversal_curves(image, magnets: dict, amplitude: float, steps: int = 20, *,
                    direction=(0.0, 0.0, 1.0), grains=None, orientations=None,
                    coupling: float = 1.0, demagnetizing=None, dipolar: bool = True,
                    initial=None, seed=None, tol: float = 1e-5, maxiter: int = 20000,
                    keep: bool = True, vacuum: float = MU0, stress=None,
                    elasticity=None) -> ReversalCurves:  # fmt: skip
    """The first-order reversal curves of a voxel image (Mayergoyz 1986; Pike et al. 1999):
    saturated at ``amplitude`` (A/m) along ``direction``, the domains relaxed down the
    descending branch on ``steps`` even intervals to ``−amplitude``, and from the domains
    at each field of it (the reversal field ``H_r``) back up to the saturation on the
    same grid (:meth:`Micromagnet.relax` at each field, the state carried along each
    curve): ``n + n (n − 1) / 2`` relaxations for ``n = steps + 1`` fields. The other
    options are those of :func:`hysteresis`; ``keep``, the domains at each reversal
    field. :class:`ReversalCurves` (its :meth:`~ReversalCurves.distribution`: the FORC
    diagram)."""
    cell = Micromagnet(image, magnets, grains=grains, orientations=orientations,
                       coupling=coupling, demagnetizing=demagnetizing, dipolar=dipolar,
                       vacuum=vacuum, stress=stress, elasticity=elasticity)  # fmt: skip
    unit = np.asarray(direction, dtype=float).reshape(3)
    if not (np.all(np.isfinite(unit)) and unit.any()):
        raise ValueError("reversal_curves: a direction of the field, not zero")
    unit = unit / np.linalg.norm(unit)
    if not (math.isfinite(amplitude) and amplitude > 0.0):
        raise ValueError("reversal_curves: a positive amplitude (A/m)")
    if not 2 <= int(steps) <= 200:
        raise ValueError("reversal_curves: from 2 to 200 steps")
    n = int(steps) + 1
    fields = float(amplitude) * (1.0 - 2.0 * np.arange(n) / int(steps))
    ms = float(cell.ms.mean())

    def along(state):
        return float(cell.mean(state) @ unit) / ms

    m = cell.initial(unit if initial is None else initial, seed=seed)
    curves = np.full((n, n), np.nan)
    reversals, total = [], 0
    for k, h in enumerate(fields):  # the descending branch
        m, used = cell.relax(m, h * unit, tol=tol, maxiter=maxiter)
        total += used
        curves[k, k] = along(m)
        reversals.append(m.copy())
    for k in range(1, n):  # each curve back up from its reversal field
        m = reversals[k]
        for j in range(k - 1, -1, -1):
            m, used = cell.relax(m, fields[j] * unit, tol=tol, maxiter=maxiter)
            total += used
            curves[k, j] = along(m)
    return ReversalCurves(fields, curves, unit, reversals if keep else [], total)


#: The demagnetizing tensors of the specimens of the runs: an infinite medium (or a long
#: rod along the field), a sphere, a thin film normal to z
SPECIMENS = {
    "medium": np.zeros((3, 3)),
    "sphere": np.eye(3) / 3.0,
    "film": np.diag([0.0, 0.0, 1.0]),
}
#: The options of the hysteresis of the runs (:func:`micromagnetic_options`)
OPTIONS = ("fields", "amplitude", "steps", "direction", "coupling", "demagnetizing",
           "dipolar", "length_unit", "tolerance", "max_iterations", "initial", "seed",
           "keep", "stress", "elastic")  # fmt: skip


def micromagnetic_options(spec, unit: str = "") -> dict:
    """The options of the hysteresis loop of a run (``homogenization.micromagnetics``),
    checked and completed: its applied ``fields`` (A/m: vectors, or magnitudes along
    ``direction``), or the loop of :func:`loop_fields` from ``amplitude`` to
    ``−amplitude`` and back in ``steps`` (20) along ``direction`` (z); the ``coupling``
    of the exchange between two grains (1); the ``demagnetizing`` tensor of the specimen
    (``medium``, ``sphere``, ``film`` — :data:`SPECIMENS` —, three factors or a 3 x 3
    tensor) and ``dipolar`` (true: the voxels act on each other by their magnetostatic
    field); ``length_unit``, the unit of length of the image, by its name or by its metres
    (by default ``unit``, that of its domain, and 1 when it names none: an image in
    metres); the ``tolerance`` on the torque (1e-5) and the ``max_iterations`` (20000)
    of each relaxation; the ``initial`` state (along the first field by default,
    ``random`` or a direction) and its ``seed``; ``keep``, the steps (from 1) whose
    domains are kept (by default all, for loops of 41 fields or fewer); ``stress``, a
    uniform applied stress on the magnetostrictive phases (Pa: its six components 11, 22,
    33, 23, 31, 12, or 3 x 3); ``elastic``, the young and the poisson of the homogeneous
    elasticity by which the free strains of the domains interact (``[young, poisson]``).
    Returns the keyword arguments of :func:`hysteresis` (``fields`` n x 3) and
    ``length_unit`` in metres."""
    spec = dict(spec or {})
    unknown = sorted(set(spec) - set(OPTIONS))
    if unknown:
        raise ValueError(f"micromagnetics: unknown options {unknown}; allowed: {list(OPTIONS)}")
    direction = np.asarray(spec.get("direction", (0.0, 0.0, 1.0)), dtype=float)
    if direction.shape != (3,) or not np.all(np.isfinite(direction)) or not direction.any():
        raise ValueError("micromagnetics.direction: three components, not all zero")
    direction = direction / np.linalg.norm(direction)
    if ("fields" in spec) == ("amplitude" in spec):
        raise ValueError("micromagnetics: the applied 'fields' (A/m), or the 'amplitude' of "
                         "a loop (and its 'steps'), one of them")  # fmt: skip
    if "fields" in spec:
        if "steps" in spec:
            raise ValueError("micromagnetics.steps: those of a loop of an 'amplitude'")
        try:
            fields = np.asarray(spec["fields"], dtype=float)
        except (TypeError, ValueError):
            fields = np.full(1, np.nan)
        if fields.ndim <= 1:
            fields = np.outer(np.atleast_1d(fields), direction)
        if fields.ndim != 2 or fields.shape[1] != 3 or not len(fields):
            raise ValueError("micromagnetics.fields: magnitudes along the direction, or "
                             "vectors of three components (A/m)")  # fmt: skip
    else:
        try:
            amplitude = float(spec["amplitude"])
        except (TypeError, ValueError):
            amplitude = math.nan
        steps = spec.get("steps", 20)
        if not (math.isfinite(amplitude) and amplitude > 0):
            raise ValueError("micromagnetics.amplitude: a positive field (A/m)")
        if not (isinstance(steps, int | np.integer) and not isinstance(steps, bool)
                and 1 <= steps <= 1000):  # fmt: skip
            raise ValueError("micromagnetics.steps: the intervals of each half of the loop, "
                             "1 to 1000")  # fmt: skip
        fields = loop_fields(amplitude, int(steps), direction)
    if not np.all(np.isfinite(fields)):
        raise ValueError("micromagnetics.fields: finite values")
    coupling = as_number(spec.get("coupling", 1.0), "micromagnetics.coupling")
    if not 0.0 <= coupling <= 1.0:
        raise ValueError("micromagnetics.coupling: the share of the exchange between grains, "
                         "0 to 1")  # fmt: skip
    demag = spec.get("demagnetizing", "medium")
    if isinstance(demag, str):
        if demag not in SPECIMENS:
            raise ValueError(f"micromagnetics.demagnetizing: one of {list(SPECIMENS)}, three "
                             "factors or a 3 x 3 tensor")  # fmt: skip
        tensor = SPECIMENS[demag]
    else:
        tensor = np.asarray(demag, dtype=float)
        tensor = np.diag(tensor) if tensor.shape == (3,) else tensor
        if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
            raise ValueError("micromagnetics.demagnetizing: three factors or a 3 x 3 tensor")
    dipolar = spec.get("dipolar", True)
    if not isinstance(dipolar, bool):
        raise ValueError("micromagnetics.dipolar: true or false")
    metres = spec.get("length_unit")
    if metres is None:
        metres = length_unit(unit, 1.0)
    try:
        metres = length_unit(metres) if known_unit(metres) else float(metres)
    except (TypeError, ValueError):
        metres = math.nan
    if not (math.isfinite(metres) and metres > 0):
        raise ValueError(f"micromagnetics.length_unit: one of {', '.join(SYMBOLS)}, or the "
                         "metres of a unit of length, a positive number")  # fmt: skip
    tol = as_number(spec.get("tolerance", 1e-5), "micromagnetics.tolerance")
    maxiter = spec.get("max_iterations", 20000)
    if not (math.isfinite(tol) and tol > 0):
        raise ValueError("micromagnetics.tolerance: a positive torque")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int | np.integer) or maxiter < 1:
        raise ValueError("micromagnetics.max_iterations: a positive integer")
    initial = spec.get("initial")
    if initial is not None and not (isinstance(initial, str) and initial == "random"):
        first = np.asarray(initial, dtype=float)
        if first.shape != (3,) or not np.all(np.isfinite(first)) or not first.any():
            raise ValueError("micromagnetics.initial: 'random' or a direction")
        initial = first
    keep = spec.get("keep")
    if keep is not None:
        steps = [int(k) for k in np.atleast_1d(keep)]
        if any(k < 1 or k > len(fields) for k in steps):
            raise ValueError(f"micromagnetics.keep: steps of the loop, 1 to {len(fields)}")
        keep = [k - 1 for k in steps]
    seed = spec.get("seed")
    stress = spec.get("stress")
    if stress is not None:
        try:
            stress = np.asarray(stress, dtype=float)
        except (TypeError, ValueError):
            stress = np.full(1, np.nan)
        if stress.shape not in ((6,), (3, 3)) or not np.all(np.isfinite(stress)):
            raise ValueError("micromagnetics.stress: six components (11, 22, 33, 23, 31, 12) "
                             "or a 3 x 3 tensor (Pa)")  # fmt: skip
        if stress.shape == (3, 3) and not np.allclose(stress, stress.T):
            raise ValueError("micromagnetics.stress: a symmetric tensor")
    elastic = spec.get("elastic")
    if elastic is not None:
        try:
            young, poisson = (float(v) for v in elastic)
        except (TypeError, ValueError):
            young = poisson = math.nan
        if not (math.isfinite(young) and young > 0.0 and -1.0 < poisson < 0.5):
            raise ValueError("micromagnetics.elastic: [young, poisson] of the homogeneous "
                             "elasticity of the cell (Pa; poisson in (-1, 0.5))")  # fmt: skip
        elastic = (young, poisson)
    return {"fields": fields, "coupling": coupling, "demagnetizing": tensor,
            "dipolar": dipolar, "length_unit": metres, "tol": tol, "maxiter": int(maxiter),
            "initial": initial, "seed": None if seed is None else int(seed),
            "keep": keep, "stress": stress, "elasticity": elastic}  # fmt: skip


def run_hysteresis(image, materials: dict, options=None, *, grains=None,
                   orientations=None) -> Hysteresis:  # fmt: skip
    """The hysteresis loop of the ferromagnetic phases of a voxel image of a run: the
    phases whose material has a ``ferromagnet`` (:class:`~morphogen.homogenization.
    materials.Material`), the others not magnetic, the image scaled by the
    ``length_unit`` of the ``options`` (:func:`micromagnetic_options`; by default that of
    its domain)."""
    from morphogen.image import VoxelImage

    opts = micromagnetic_options(options, unit_of(image))
    magnets = {int(p): m.ferromagnet for p, m in materials.items()
               if not m.void and getattr(m, "ferromagnet", None) is not None}  # fmt: skip
    if not magnets:
        raise ValueError("hysteresis: no ferromagnetic phase (a material with a "
                         "'ferromagnet')")  # fmt: skip
    if not isinstance(image, VoxelImage):
        raise ValueError("hysteresis: the domains of micromagnetics are computed on voxel "
                         "images (the FFT of the demagnetizing field; periodic)")  # fmt: skip
    scale = opts.pop("length_unit")
    scaled = VoxelImage(image.data, tuple(float(h) * scale for h in image.spacing),
                        periodic=True)  # fmt: skip
    for p, magnet in magnets.items():
        h = float(max(scaled.spacing))
        if (image.data == p).any() and h > 2.0 * magnet.exchange_length:
            import logging

            logging.getLogger("morphogen").warning(
                "hysteresis: voxels of %.3g m, coarser than twice the exchange length of "
                "phase %d (%.3g m): its walls are not resolved", h, p, magnet.exchange_length,
            )  # fmt: skip
    return hysteresis(scaled, magnets, opts.pop("fields"), grains=grains,
                      orientations=orientations, **opts)  # fmt: skip


def run_reversal_curves(image, materials: dict, options=None, *, grains=None,
                        orientations=None) -> ReversalCurves:  # fmt: skip
    """The first-order reversal curves of the ferromagnetic phases of a voxel image of a
    run (as :func:`run_hysteresis`), on the grid of the ``amplitude`` and the ``steps`` of
    the ``options`` (:func:`micromagnetic_options`; 20 steps by default, ``n²/2``
    relaxations) along their ``direction``."""
    from morphogen.image import VoxelImage

    spec = dict(options or {})
    if "fields" in spec:
        raise ValueError("reversal_curves: the 'amplitude' and the 'steps' of the regular "
                         "grid of the curves, not 'fields'")  # fmt: skip
    opts = micromagnetic_options(spec, unit_of(image))
    magnets = {int(p): m.ferromagnet for p, m in materials.items()
               if not m.void and getattr(m, "ferromagnet", None) is not None}  # fmt: skip
    if not magnets:
        raise ValueError("reversal_curves: no ferromagnetic phase (a material with a "
                         "'ferromagnet')")  # fmt: skip
    if not isinstance(image, VoxelImage):
        raise ValueError("reversal_curves: the domains of micromagnetics are computed on "
                         "voxel images (periodic)")  # fmt: skip
    scale = opts.pop("length_unit")
    scaled = VoxelImage(image.data, tuple(float(h) * scale for h in image.spacing),
                        periodic=True)  # fmt: skip
    for key in ("fields", "keep"):
        opts.pop(key)
    return reversal_curves(scaled, magnets, float(spec["amplitude"]), int(spec.get("steps", 20)),
                           direction=spec.get("direction", (0.0, 0.0, 1.0)), grains=grains,
                           orientations=orientations, keep=False, **opts)  # fmt: skip


def domain_colours(m: np.ndarray, magnetic: np.ndarray | None = None) -> np.ndarray:
    """The colours of a section of the magnetization (``m``: nx x ny x 3): its direction
    in the plane as the hue, its component out of the plane as the lightness (white
    up, black down); grey where it is not magnetic. RGB in [0, 1]."""
    import colorsys

    m = np.asarray(m, dtype=float)
    hue = (np.arctan2(m[..., 1], m[..., 0]) / (2.0 * np.pi)) % 1.0
    light = 0.5 + 0.45 * np.clip(m[..., 2], -1.0, 1.0)
    rgb = np.vectorize(colorsys.hls_to_rgb)(hue, light, np.full(hue.shape, 0.9))
    out = np.stack(rgb, axis=-1)
    if magnetic is not None:
        out[~np.asarray(magnetic, dtype=bool)] = 0.6
    return out
