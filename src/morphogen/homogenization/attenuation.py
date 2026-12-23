"""Waves in homogenized viscoelastic media: their speed and their attenuation by the
dissipation of the phases; the damped Bloch waves of a periodic cell, which also scatter.

**The homogenized medium.** The effective complex stiffness ``C*(omega)`` of a cell
(:func:`~morphogen.homogenization.harmonic.dynamic_stiffness`: the quasi-static regime,
wavelengths much longer than the cell) and its mean density ``rho = <rho>`` make a
viscoelastic medium. With the time dependence ``exp(i omega t)``, a plane wave ``u = p
exp(i (omega t - k n.x))`` along the unit direction ``n`` solves the Christoffel problem

    Gamma*(n) p = M* p,      Gamma*_ik = C*_ijkl n_j n_l,      M* = rho v*^2,

whose three complex eigenvalues, the moduli of the waves (``K* + 4/3 G*`` and ``G*`` in an
isotropic medium), give the wavenumbers ``k = omega sqrt(rho / M*)`` (``Re k > 0``, ``Im k
<= 0`` since the loss ``Im M* >= 0``): the phase velocity ``omega / Re k``, the attenuation
``alpha = -Im k`` (nepers per unit length: the amplitude decays as ``exp(-alpha x)``), the
inverse quality factor ``1 / Q = Im M* / Re M*`` and the loss per wavelength ``2 pi alpha /
Re k`` (nepers; about ``pi / Q`` for weak losses). :func:`plane_waves` takes the tensors,
:func:`wave_attenuation` a sample (voxel image or mesh of a periodic cell) and its
materials, with densities.

**The damped Bloch waves.** The homogenized medium does not scatter: its attenuation is
that of the dissipation alone. A cell periodic along an axis guides Bloch waves ``u(x + L
e) = lambda u(x)``, ``lambda = exp(-i k L)``, whose complex wavenumbers hold both the
dissipation and the scattering by the heterogeneities (the band gaps of an elastic
laminate attenuate without dissipating). :func:`bloch_attenuation` computes them by the
wave finite element method (Mace, Duhamel & Brennan 2005; Waki, Mace & Brennan 2009):
the dynamic stiffness ``D = K*(omega) - omega^2 M`` of the cell (periodic across the axis,
the transverse wavenumber zero), condensed on its two faces normal to the axis, and the
quadratic eigenproblem ``(lambda^2 D_LR + lambda (D_LL + D_RR) + D_RL) q_L = 0`` of the
continuity of the displacements and the balance of the forces with the next cell; the
waves ``|lambda| <= 1`` decay along the axis. :func:`laminate_bloch` gives the exact
multipliers of a laminate across its layers by the transfer matrices of Rytov (1956),
``lambda + 1 / lambda = tr(T_n ... T_1)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from morphogen.homogenization.materials import Material, bulk_shear
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh

#: The three plane waves along a direction: the quasi-longitudinal one, then the two
#: quasi-transverse ones, the faster first
MODES = ("P", "S1", "S2")
#: The scalar entries of the waves of the isotropic part of a stiffness, at each frequency
#: (numbered from 1): their phase velocity, attenuation (nepers per unit length) and
#: inverse quality factor
STEMS = (
    "p_velocity",
    "p_attenuation",
    "p_inverse_quality",
    "s_velocity",
    "s_attenuation",
    "s_inverse_quality",
)
#: Multipliers this close to the unit circle (``|ln |lambda||``) are those of waves that
#: propagate without decaying: the forward one is that of positive phase velocity
_CIRCLE = 1e-7
#: Where the eigenproblem of the multipliers is inverted: away from the unit circle, on which
#: lie those of the waves that an undamped cell lets through
_SHIFT = 1.5 * np.exp(1j)


def _unit(direction) -> np.ndarray:
    n = np.asarray(direction, dtype=float).reshape(3)
    norm = float(np.linalg.norm(n))
    if not norm > 0.0:
        raise ValueError("a direction: a nonzero vector of three components")
    return n / norm


def _projector(n: np.ndarray) -> np.ndarray:
    """The 3 x 6 matrix ``N`` of a direction: ``N^T p`` are the strains (Voigt order 11 22
    33 23 31 12, engineering shears) of the gradient ``n (x) p``, ``N s`` the traction of
    the stress ``s`` on the plane of normal ``n``."""
    n1, n2, n3 = n
    return np.array(
        [
            [n1, 0.0, 0.0, 0.0, n3, n2],
            [0.0, n2, 0.0, n3, 0.0, n1],
            [0.0, 0.0, n3, n2, n1, 0.0],
        ]
    )


def christoffel(stiffness, direction) -> np.ndarray:
    """The Christoffel (acoustic) tensor ``Gamma_ik = C_ijkl n_j n_l`` (3 x 3) of a
    stiffness (6 x 6 in the Voigt order 11 22 33 23 31 12 with engineering shears, real or
    complex) along a direction (normalized here)."""
    c = np.asarray(stiffness)
    if c.shape != (6, 6):
        raise ValueError(f"christoffel: a 6 x 6 stiffness, got the shape {c.shape}")
    projector = _projector(_unit(direction))
    return projector @ c @ projector.T


def _modes(gamma: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The moduli and unit polarizations (rows) of the waves of a Christoffel tensor along
    ``n``, in the order of :data:`MODES`: the polarization nearest to ``n`` first, then
    the others by decreasing storage modulus."""
    values, vectors = np.linalg.eig(gamma)
    vectors = vectors / np.linalg.norm(vectors, axis=0)
    longitudinal = int(np.argmax(np.abs(n @ vectors)))
    others = sorted((j for j in range(3) if j != longitudinal), key=lambda j: -values[j].real)
    order = [longitudinal, *others]
    rows = vectors[:, order].T
    largest = rows[np.arange(3), np.argmax(np.abs(rows), axis=1)]
    return values[order], rows * (np.abs(largest) / largest)[:, None]


def _wavenumbers(frequencies: np.ndarray, density: float, moduli: np.ndarray) -> np.ndarray:
    omega = np.asarray(frequencies, dtype=float).reshape((-1,) + (1,) * (moduli.ndim - 1))
    with np.errstate(invalid="ignore"):  # (the moduli of a sample that carries no wave are NaN)
        return omega * np.sqrt(density / np.asarray(moduli, dtype=complex))


def _inverse_quality(moduli: np.ndarray) -> np.ndarray:
    moduli = np.asarray(moduli, dtype=complex)
    return moduli.imag / moduli.real


@dataclass
class WaveAttenuation:
    """The plane waves of a homogenized viscoelastic medium at angular ``frequencies``
    (rad per unit time) along unit ``directions`` (d x 3), its mean ``density``: the
    complex ``moduli`` ``M* = rho v*^2`` (frequencies x directions x 3, the waves of
    :data:`MODES`) and their unit ``polarizations`` (frequencies x directions x 3 x 3, a
    row per wave), and the moduli of the waves of the isotropic part of the stiffness
    (``isotropic``: frequencies x 2, ``K* + 4/3 G*`` and ``G*``)."""

    frequencies: np.ndarray
    directions: np.ndarray
    density: float
    moduli: np.ndarray
    polarizations: np.ndarray
    isotropic: np.ndarray

    @property
    def wavenumbers(self) -> np.ndarray:
        """The complex wavenumbers ``k = omega sqrt(rho / M*)``: ``Re k > 0``, ``Im k <=
        0``."""
        return _wavenumbers(self.frequencies, self.density, self.moduli)

    @property
    def phase_velocity(self) -> np.ndarray:
        """``omega / Re k``."""
        k = self.wavenumbers
        return self.frequencies[:, None, None] / k.real

    @property
    def attenuation(self) -> np.ndarray:
        """``alpha = -Im k``: nepers per unit length (``20 / ln 10`` = 8.686 dB a neper)."""
        return -self.wavenumbers.imag

    @property
    def inverse_quality(self) -> np.ndarray:
        """``1 / Q = Im M* / Re M*``: the loss factor of the modulus of each wave."""
        return _inverse_quality(self.moduli)

    @property
    def quality(self) -> np.ndarray:
        """``Q = Re M* / Im M*`` (infinite for an elastic medium)."""
        inverse = self.inverse_quality
        with np.errstate(divide="ignore"):
            return np.where(inverse > 0.0, 1.0 / np.where(inverse > 0.0, inverse, 1.0), np.inf)

    @property
    def wavelengths(self) -> np.ndarray:
        """``2 pi / Re k``."""
        return 2.0 * np.pi / self.wavenumbers.real

    @property
    def loss_per_wavelength(self) -> np.ndarray:
        """``alpha`` times the wavelength: the nepers lost over a wavelength."""
        k = self.wavenumbers
        return -2.0 * np.pi * k.imag / k.real

    def isotropic_waves(self) -> dict[str, np.ndarray]:
        """The P and S waves of the isotropic part of the stiffness (each frequencies x
        2, P then S): ``"wavenumbers"``, ``"velocity"``, ``"attenuation"``,
        ``"inverse_quality"``."""
        k = _wavenumbers(self.frequencies, self.density, self.isotropic)
        return {
            "wavenumbers": k,
            "velocity": self.frequencies[:, None] / k.real,
            "attenuation": -k.imag,
            "inverse_quality": _inverse_quality(self.isotropic),
        }

    def entries(self) -> dict[str, float]:
        """Scalar entries for the tables of results and the statistics of RVE studies, the
        frequencies numbered from 1 (:data:`STEMS`): the phase velocity, the attenuation
        and the inverse quality factor of the P and S waves of the isotropic part of the
        stiffness (``p_velocity_1``, ``p_attenuation_1``, ``p_inverse_quality_1``,
        ``s_velocity_1`` ...)."""
        waves = self.isotropic_waves()
        out: dict[str, float] = {}
        for i in range(len(self.frequencies)):
            for j, wave in enumerate(("p", "s")):
                out[f"{wave}_velocity_{i + 1}"] = float(waves["velocity"][i, j])
                out[f"{wave}_attenuation_{i + 1}"] = float(waves["attenuation"][i, j])
                out[f"{wave}_inverse_quality_{i + 1}"] = float(waves["inverse_quality"][i, j])
        return out

    def to_dict(self) -> dict:
        """The waves as plain arrays (for JSON) and the scalar :meth:`entries`: along each
        direction and for each wave of :data:`MODES`, the ``velocity``, ``attenuation``,
        ``inverse_quality`` and ``loss_per_wavelength`` (frequencies x directions x 3),
        the storage and loss parts of the ``moduli``."""
        out = {
            "kind": "waves",
            "frequencies": self.frequencies,
            "directions": self.directions,
            "density": float(self.density),
            "modes": list(MODES),
            "velocity": self.phase_velocity,
            "attenuation": self.attenuation,
            "inverse_quality": self.inverse_quality,
            "loss_per_wavelength": self.loss_per_wavelength,
            "storage": self.moduli.real,
            "loss": self.moduli.imag,
        }
        out.update(self.entries())
        return out


def _directions(directions) -> np.ndarray:
    if directions is None:
        return np.eye(3)
    d = np.atleast_2d(np.asarray(directions, dtype=float))
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError("directions: vectors of three components (d x 3)")
    return np.array([_unit(row) for row in d])


def plane_waves(stiffness, density: float, frequencies=None, directions=None) -> WaveAttenuation:
    """The plane waves of a homogeneous viscoelastic medium of complex ``stiffness`` and
    ``density``: a :class:`~morphogen.homogenization.harmonic.HarmonicResponse` of a
    stiffness (its tensors at its frequencies), or tensors (frequencies x 6 x 6, or one 6
    x 6) at the angular ``frequencies``; along ``directions`` (d x 3, normalized here; by
    default the three axes). :class:`WaveAttenuation`."""
    from morphogen.homogenization.harmonic import HarmonicResponse, _frequencies

    if isinstance(stiffness, HarmonicResponse):
        if stiffness.kind != "stiffness":
            raise ValueError(f"plane waves: a stiffness, not a {stiffness.kind}")
        tensors, freqs = stiffness.tensors, stiffness.frequencies
    else:
        tensors = np.asarray(stiffness, dtype=complex)
        tensors = tensors[None] if tensors.ndim == 2 else tensors
        if frequencies is None:
            raise ValueError("plane waves: give the angular frequencies of the tensors")
        freqs = _frequencies(frequencies)
        if tensors.shape != (freqs.size, 6, 6):
            raise ValueError(
                f"plane waves: {freqs.size} stiffnesses (6 x 6) for {freqs.size} frequencies, "
                f"got the shape {tensors.shape}"
            )
    rho = float(density)
    if not rho > 0.0:
        raise ValueError("plane waves: a positive density")
    dirs = _directions(directions)
    moduli = np.zeros((freqs.size, len(dirs), 3), dtype=complex)
    polarizations = np.zeros((freqs.size, len(dirs), 3, 3), dtype=complex)
    isotropic = np.zeros((freqs.size, 2), dtype=complex)
    for i, c in enumerate(tensors):
        c = 0.5 * (c + c.T)
        for j, n in enumerate(dirs):
            moduli[i, j], polarizations[i, j] = _modes(christoffel(c, n), n)
        diagonal = c[0, 0] + c[1, 1] + c[2, 2]
        off = c[0, 1] + c[0, 2] + c[1, 2]
        shear = (diagonal - off + 3.0 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15.0
        bulk = (diagonal + 2.0 * off) / 9.0
        isotropic[i] = (bulk + 4.0 * shear / 3.0, shear)
    return WaveAttenuation(np.asarray(freqs, float), dirs, rho, moduli, polarizations, isotropic)


def mean_density(sample, materials: dict[int, Material]) -> float:
    """The mean density ``<rho>`` of a voxel image or of the mesh of a cell over its whole
    volume (pores weigh nothing: zero for a sample without material), from the densities of its
    solid phases."""
    from morphogen.analysis import phase_fractions
    from morphogen.homogenization.postprocess import effective_density

    if isinstance(sample, VoxelImage):
        fractions = phase_fractions(sample)
    elif isinstance(sample, TetMesh):
        volumes = np.abs(sample.volumes())
        total = sample.box_volume
        fractions = {
            int(p): float(volumes[sample.phase == p].sum() / total) for p in np.unique(sample.phase)
        }
    else:
        raise ValueError("mean density: a voxel image or a tetrahedral mesh")
    if all(p in materials and materials[p].void for p in fractions):
        return 0.0
    density = effective_density(fractions, materials)
    if density is None or not density > 0.0:
        raise ValueError("waves: give the density of each solid phase (Material(density=...))")
    return density


def wave_attenuation(
    sample,
    materials: dict[int, Material],
    frequencies,
    *,
    directions=None,
    dtemp: float = 0.0,
    grains=None,
    orientations=None,
    tol: float = 1e-8,
    maxiter: int | None = None,
    solver: str = "auto",
    integration: str = "full",
) -> WaveAttenuation:
    """The plane waves of the homogenized medium of a periodic voxel image or of the mesh
    of a periodic cell at the angular ``frequencies``: its complex stiffness
    (:func:`~morphogen.homogenization.harmonic.dynamic_stiffness`, the viscoelastic
    phases at their complex moduli at the change of temperature ``dtemp``; ``grains``,
    ``orientations``, ``tol``, ``maxiter``, and on a mesh ``solver`` and ``integration``)
    and its mean density (:func:`mean_density`), along ``directions`` (by default the
    axes). The attenuation of the dissipation alone, valid for wavelengths much longer
    than the cell (:func:`bloch_attenuation` checks it). :class:`WaveAttenuation`."""
    from morphogen.homogenization.harmonic import dynamic_stiffness

    density = mean_density(sample, materials)
    response = dynamic_stiffness(sample, materials, frequencies, dtemp=dtemp, grains=grains,
                                 orientations=orientations, tol=tol, maxiter=maxiter,
                                 solver=solver, integration=integration)  # fmt: skip
    if density == 0.0:  # (a sample without material carries no wave)
        shape = (len(response.frequencies), len(_directions(directions)), 3)
        none = [np.full(s, complex(np.nan, np.nan)) for s in (shape, (*shape, 3), (shape[0], 2))]
        return WaveAttenuation(response.frequencies, _directions(directions), 0.0, *none)
    return plane_waves(response, density, directions=directions)


# -- damped Bloch waves ----------------------------------------------------------------


@dataclass
class BlochAttenuation:
    """The damped Bloch waves of a cell periodic along an ``axis`` at the angular
    ``frequencies``, its ``period`` along it: the ``multipliers`` ``lambda = exp(-i k L)``
    of the waves that decay along the axis (frequencies x waves, the least attenuated
    first; ``nan`` past those found), the mean displacement of the face of each wave
    (``polarizations``, frequencies x waves x 3, unit) and its ``coherence`` (the norm of
    that mean over the root mean square of the displacement of the face: 1 for a plane
    wave, 0 for a wave that only moves the face about)."""

    frequencies: np.ndarray
    period: float
    axis: int
    multipliers: np.ndarray
    polarizations: np.ndarray
    coherence: np.ndarray

    @property
    def wavenumbers(self) -> np.ndarray:
        """``k = i ln(lambda) / L``: ``Re k`` in the first Brillouin zone ``(-pi / L, pi /
        L]``, ``Im k <= 0``."""
        return 1j * np.log(self.multipliers) / self.period

    @property
    def attenuation(self) -> np.ndarray:
        """``-Im k = -ln|lambda| / L``: nepers per unit length."""
        return -np.log(np.abs(self.multipliers)) / self.period

    @property
    def phase_velocity(self) -> np.ndarray:
        """``omega / Re k`` (``Re k`` folded into the first Brillouin zone)."""
        return self.frequencies[:, None] / self.wavenumbers.real

    @property
    def longitudinal(self) -> np.ndarray:
        """The share of the mean displacement of each wave along the axis (1:
        longitudinal, 0: transverse)."""
        return np.abs(self.polarizations[..., self.axis])

    def wave(self, kind: str = "P", *, coherence: float = 0.5) -> np.ndarray:
        """The index of the least attenuated wave of each frequency that is longitudinal
        (``"P"``: its mean displacement nearer to the axis than across it) or transverse
        (``"S"``) and coherent (its :attr:`coherence` above ``coherence``); -1 where none
        is."""
        if kind not in ("P", "S"):
            raise ValueError(f"wave: 'P' or 'S', got {kind!r}")
        along = self.longitudinal >= np.sqrt(0.5)
        chosen = (along if kind == "P" else ~along) & (self.coherence >= coherence)
        chosen &= np.isfinite(self.multipliers)
        first = np.argmax(chosen, axis=1)
        return np.where(chosen.any(axis=1), first, -1)

    def of(self, kind: str = "P", **options) -> dict[str, np.ndarray]:
        """The wavenumber, attenuation and phase velocity of the wave :meth:`wave` picks
        at each frequency (``nan`` where none is)."""
        index = self.wave(kind, **options)
        rows = np.arange(len(self.frequencies))
        found = index >= 0
        take = np.where(found, index, 0)
        k = np.where(found, self.wavenumbers[rows, take], np.nan)
        return {
            "wavenumbers": k,
            "attenuation": np.where(found, self.attenuation[rows, take], np.nan),
            "velocity": np.where(found, self.phase_velocity[rows, take], np.nan),
        }


def _forward(values: np.ndarray) -> np.ndarray:
    """The multipliers of the waves that go forward along the axis: those that decay
    (``|lambda| < 1``), and of those on the unit circle the ones of positive phase
    velocity (``arg lambda < 0``); finite and nonzero."""
    finite = np.isfinite(values) & (np.abs(values) > 0.0)
    out = np.zeros(values.shape, dtype=bool)
    log_abs = np.log(np.abs(values[finite]))
    angle = np.angle(values[finite])
    out[finite] = (log_abs < -_CIRCLE) | ((np.abs(log_abs) <= _CIRCLE) & (angle < 0.0))
    return out


def _sorted_waves(values: np.ndarray, count: int) -> np.ndarray:
    """The indices of the ``count`` forward waves (:func:`_forward`) least attenuated, those
    that do not decay in the order of their phases (the longest wave first)."""
    chosen = np.flatnonzero(_forward(values))
    decay = -np.log(np.abs(values[chosen]))
    decay[decay <= _CIRCLE] = 0.0
    order = np.lexsort((np.abs(np.angle(values[chosen])), decay))
    return chosen[order][:count]


#: The consistent mass matrices of the 3- and 6-node triangles of unit area (corners, then
#: the mid-edge nodes between corners 0-1, 1-2 and 2-0): ``int N_a N_b dA``
_FACE_MASS = {
    1: (np.ones((3, 3)) + np.eye(3)) / 12.0,
    2: np.array(
        [
            [6, -1, -1, 0, -4, 0],
            [-1, 6, -1, 0, 0, -4],
            [-1, -1, 6, -4, 0, 0],
            [0, 0, -4, 32, 16, 16],
            [-4, 0, 0, 16, 32, 16],
            [0, -4, 0, 16, 16, 32],
        ],
        dtype=float,
    )
    / 180.0,
}


def _face_mass(mesh: TetMesh, axis: int, t_nodes: sp.csr_matrix, masters: np.ndarray) -> np.ndarray:
    """The mass matrix of the face ``axis = lower`` (``int N_a N_b dA``, flat faces) on the
    given master nodes of the periodic map ``t_nodes``: the mean of a field over the face
    is ``1^T M q / A`` and its mean square ``q^H M q / A``, ``A = 1^T M 1``."""
    faces = mesh.boundary_faces(axis, 0)
    corners = mesh.nodes[faces[:, :3]]
    areas = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    reference = _FACE_MASS[mesh.order]
    size = reference.shape[0]
    rows = np.repeat(faces, size, axis=1).ravel()
    cols = np.tile(faces, (1, size)).ravel()
    values = (areas[:, None, None] * reference).ravel()
    face = sp.csr_matrix((values, (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    reduced = (t_nodes.T @ face @ t_nodes).tocsr()
    return reduced[masters][:, masters].toarray()


def bloch_attenuation(
    mesh: TetMesh,
    materials: dict[int, Material],
    frequencies,
    *,
    axis: int = 0,
    count: int = 6,
    dtemp: float = 0.0,
    integration: str = "full",
) -> BlochAttenuation:
    """The damped Bloch waves along ``axis`` of the conforming mesh of a periodic cell (its
    faces normal to the axis matching), periodic across the axis (the transverse
    wavenumber zero), at the angular ``frequencies``: the viscoelastic phases at their
    complex moduli (at the change of temperature ``dtemp``), the densities of the
    materials, by the wave finite element method (see the module). The ``count`` waves
    least attenuated, the dissipation and the scattering together: their wavenumbers,
    attenuation, phase velocities and polarizations (:class:`BlochAttenuation`). Each
    frequency factorizes the interior of the cell and solves a dense eigenproblem twice
    the size of the degrees of freedom of a face: for cells of a few thousand nodes."""
    from morphogen.homogenization.bloch import mass_matrix
    from morphogen.homogenization.fe import FEElasticProblem, assemble, periodic_map
    from morphogen.homogenization.harmonic import _frequencies, complex_laws, viscous_rows

    freqs = _frequencies(frequencies)
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"bloch_attenuation: an axis among 0, 1 and 2, got {axis}")
    count = int(count)
    if count < 1:
        raise ValueError("bloch_attenuation: at least one wave")
    if mesh.whole:
        raise ValueError("bloch_attenuation: mesh the cell in its box (cells='box')")
    problem = FEElasticProblem(mesh, materials, "periodic", integration=integration)
    if problem.empty:
        raise ValueError("bloch_attenuation: no material carries the mesh")
    m = problem.mesh  # without its pores
    density = []
    for p in m.phase:
        rho = materials[int(p)].density
        if rho is None or not rho > 0.0:
            raise ValueError("bloch_attenuation: give the density of each solid phase")
        density.append(float(rho))
    mass = sp.kron(mass_matrix(m, np.asarray(density)), sp.identity(3)).tocsr()
    transverse = tuple(a for a in range(3) if a != axis)
    t_nodes, masters, _ = periodic_map(m, transverse)
    t_nodes = sp.csr_matrix(t_nodes)
    t = sp.kron(t_nodes, sp.identity(3)).tocsr()
    tol = m.tolerance()
    x = m.nodes[masters, axis]
    left = np.flatnonzero(np.abs(x - m.lower[axis]) <= tol)
    right = np.flatnonzero(np.abs(x - m.upper[axis]) <= tol)
    if left.size == 0 or left.size != right.size:
        raise ValueError("bloch_attenuation: the faces of the cell normal to the axis must match")
    across = list(transverse)
    gap, near = cKDTree(m.nodes[masters[left]][:, across]).query(m.nodes[masters[right]][:, across])
    if np.any(gap > 1e-7 * float(np.max(m.size))) or np.unique(near).size != near.size:
        raise ValueError("bloch_attenuation: the faces of the cell normal to the axis must match")
    paired = np.empty_like(right)
    paired[near] = right  # paired[i]: the master of the right face across from left[i]
    interior = np.setdiff1d(np.arange(masters.size), np.concatenate([left, paired]))

    def dofs(columns):
        return (3 * columns[:, None] + np.arange(3)).ravel()

    lefts, rights, inner = dofs(left), dofs(paired), dofs(interior)
    ends = np.concatenate([lefts, rights])
    n_face = lefts.size
    face_mass = _face_mass(m, axis, t_nodes, left)
    face_area = float(face_mass.sum())
    viscous = viscous_rows(problem, materials)
    multipliers = np.full((freqs.size, count), np.nan + 0j)
    polarizations = np.zeros((freqs.size, count, 3), dtype=complex)
    coherence = np.zeros((freqs.size, count))
    for i, omega in enumerate(freqs):
        laws = complex_laws(problem.table.matrices, viscous, omega, dtemp)
        scheme = problem.integration
        stiffness = assemble(m, 3, problem.mat, np.ascontiguousarray(laws.real), scheme)
        if np.any(laws.imag):
            stiffness = stiffness + 1j * assemble(
                m, 3, problem.mat, np.ascontiguousarray(laws.imag), scheme
            )
        dynamic = (t.T @ (stiffness - omega**2 * mass) @ t).tocsr()
        reduced = dynamic[ends][:, ends].toarray().astype(complex)
        if inner.size:
            d_ii = dynamic[inner][:, inner].tocsc().astype(complex)
            try:
                solve = spla.splu(d_ii, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=1e-3,
                                  options={"SymmetricMode": True})  # fmt: skip
            except RuntimeError:
                raise ValueError(
                    f"bloch_attenuation: at {omega:g} rad per unit time the interior of the "
                    "cell resonates with its faces held (an undamped cell): shift the frequency"
                ) from None
            coupling = solve.solve(dynamic[inner][:, ends].toarray().astype(complex))
            reduced -= dynamic[ends][:, inner] @ coupling
        d_ll = reduced[:n_face, :n_face]
        d_lr = reduced[:n_face, n_face:]
        d_rl = reduced[n_face:, :n_face]
        d_rr = reduced[n_face:, n_face:]
        scale = float(np.mean(np.abs(np.diag(d_ll)))) or 1.0
        zero = np.zeros((n_face, n_face), dtype=complex)
        unit = scale * np.eye(n_face)
        pencil_a = np.block([[zero, unit], [-d_rl, -(d_ll + d_rr)]])
        pencil_b = np.block([[unit, zero], [zero, d_lr]])
        # (the standard eigenproblem of the pencil shifted and inverted: the same waves as
        # by the QZ algorithm, which takes ten times as long)
        inverse, vectors = sla.eig(sla.solve(pencil_a - _SHIFT * pencil_b, pencil_b))
        with np.errstate(divide="ignore", invalid="ignore"):  # (an infinite multiplier)
            values = _SHIFT + 1.0 / inverse
        chosen = _sorted_waves(values, count)
        multipliers[i, : chosen.size] = values[chosen]
        for j, c in enumerate(chosen):
            q = vectors[:n_face, c].reshape(-1, 3)
            mean = face_mass.sum(axis=0) @ q / face_area
            rms = np.sqrt(max(float(np.real(np.sum(q.conj() * (face_mass @ q)))), 0.0) / face_area)
            norm = float(np.linalg.norm(mean))
            coherence[i, j] = norm / rms if rms > 0.0 else 0.0
            if norm > 1e-9 * rms:
                p = mean / norm
                largest = p[np.argmax(np.abs(p))]
                polarizations[i, j] = p * (np.abs(largest) / largest)
    return BlochAttenuation(freqs, float(m.size[axis]), axis, multipliers, polarizations, coherence)


def _layer_moduli(material: Material, omega: float, wave: str, dtemp: float) -> complex:
    """The modulus of a P (``lambda + 2 mu``) or S (``mu``) wave of an isotropic layer, at
    its complex moduli if viscoelastic."""
    if not isinstance(material, Material) or material.void or material.young is None:
        raise ValueError("laminate_bloch: isotropic elastic layers (young, poisson)")
    k, g = bulk_shear(material.young, material.poisson)
    if material.viscoelasticity is not None:
        k, g = material.viscoelasticity.complex_moduli(omega, k, g, dtemp)
    return complex(k + 4.0 * g / 3.0) if wave == "p" else complex(g)


def laminate_bloch(
    layers, frequencies, *, wave: str = "p", axis: int = 2, dtemp: float = 0.0
) -> BlochAttenuation:
    """The exact Bloch waves across a periodic laminate of isotropic layers ``(thickness,
    material)`` (a period; the materials with a density, viscoelastic or elastic), at the
    angular ``frequencies``: the P (``wave="p"``) or S (``"s"``) wave normal to the layers,
    by the transfer matrices of Rytov, ``T = prod [[cos kh, sin kh / (omega Z)], [-omega Z
    sin kh, cos kh]]`` (``k = omega sqrt(rho / M)``, the impedance ``Z = sqrt(rho M)``),
    whose multipliers solve ``lambda + 1 / lambda = tr T``: one wave per frequency
    (:class:`BlochAttenuation`, the polarization along the ``axis`` of the stacking for P,
    across it for S)."""
    from morphogen.homogenization.harmonic import _frequencies

    if wave not in ("p", "s"):
        raise ValueError(f"laminate_bloch: wave 'p' or 's', got {wave!r}")
    layers = list(layers)
    if not layers:
        raise ValueError("laminate_bloch: at least one layer")
    freqs = _frequencies(frequencies)
    period = 0.0
    for layer in layers:
        thickness = float(layer[0])
        if not thickness > 0.0:
            raise ValueError("laminate_bloch: positive thicknesses")
        if layer[1].density is None or not layer[1].density > 0.0:
            raise ValueError("laminate_bloch: each layer of a material with a density")
        period += thickness
    multipliers = np.zeros((freqs.size, 1), dtype=complex)
    for i, omega in enumerate(freqs):
        transfer = np.eye(2, dtype=complex)
        for thickness, material in ((float(a), b) for a, b in layers):
            modulus = _layer_moduli(material, omega, wave, dtemp)
            rho = float(material.density)
            kh = omega * np.sqrt(rho / modulus) * thickness
            impedance = omega * np.sqrt(rho * modulus)
            layer = np.array([[np.cos(kh), np.sin(kh) / impedance],
                              [-impedance * np.sin(kh), np.cos(kh)]])  # fmt: skip
            transfer = layer @ transfer
        trace = transfer[0, 0] + transfer[1, 1]
        root = np.sqrt(trace * trace - 4.0 + 0j)
        roots = np.array([(trace + root) / 2.0, (trace - root) / 2.0])
        chosen = _sorted_waves(roots, 1)
        multipliers[i, 0] = roots[chosen[0]] if chosen.size else np.nan
    unit = np.zeros(3)
    unit[int(axis)] = 1.0
    if wave == "s":
        unit = np.roll(unit, 1)
    polarizations = np.broadcast_to(unit, (freqs.size, 1, 3)).astype(complex)
    return BlochAttenuation(freqs, period, int(axis), multipliers, polarizations,
                            np.ones((freqs.size, 1)))  # fmt: skip
