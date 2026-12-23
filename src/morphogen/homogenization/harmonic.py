"""Harmonic (frequency-domain) homogenization of periodic voxel images and of the
conforming meshes of periodic cells: effective properties of phases whose laws are
complex, in the quasi-static regime where the wavelengths are much longer than the
microstructure.

A harmonic excitation ``exp(i omega t)`` of linear dissipative phases has complex laws:

* **viscoelastic solids** (the correspondence principle): the complex moduli ``K*(omega)``
  and ``G*(omega)`` of the Prony series of each phase (:class:`~morphogen.homogenization.
  laws.Viscoelasticity`) give the effective complex stiffness ``C*(omega) = C' + i C''``:
  storage and loss moduli, loss factors (:func:`dynamic_stiffness`);
* **conductors and dielectrics** (quasi-static electromagnetism): the complex conductivity
  ``sigma* = sigma + i omega eps`` of each phase gives the effective conductivity and
  permittivity of the composite at each frequency, with the interfacial polarization of
  Maxwell, Wagner and Sillars where conducting inclusions charge their interfaces
  (:func:`complex_conductivity`);
* **optics** in the long-wavelength limit: the complex permittivities ``(n + i k)^2`` of
  the phases at a wavelength give the effective permittivity tensor of the composite, its
  refractive indices and its absorption (form birefringence, effective media of
  nanocomposites: :func:`effective_index`).

All are the same problem (:func:`harmonic_tensor`): the periodic problem of a field with
a complex symmetric law ``L = L' + i L''``, whose real form doubles the field,

    [ L'  -L''] [Z']   [ S']
    [-L'' -L' ] [Z''] = [-S''],

a real symmetric law that is not definite, solved by the coupled solver of
:mod:`morphogen.homogenization.coupled` (MINRES preconditioned in Fourier space) for the
unit real loadings. The laws are first turned by a phase ``exp(i theta)`` that centres
them about the real axis, so that their real parts are positive definite whenever the
laws of the phases lie in an open half of the complex plane (dielectrics and metals of
negative permittivity together, lossy phases with lossless ones). The effective tensors
are complex symmetric; :func:`~morphogen.homogenization.coupled.laminate` gives those of
layers exactly.

On the tetrahedral mesh of a periodic cell (:class:`~morphogen.mesh.tetra.TetMesh`) the
same laws are assembled by finite elements, their real and imaginary parts as the real
problems, and the complex system factorized or solved by conjugate orthogonal conjugate
gradients preconditioned by the multigrid of its real part (:func:`_mesh_tensor`).

The effective complex modulus of a viscoelastic composite is a rational function of the
frequency: :func:`prony_series` fits its Prony series (its own relaxation times) and
:func:`effective_viscoelasticity` gives the isotropic viscoelastic material of the
composite, its macroscopic law in time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares, nnls

from morphogen.homogenization.coupled import CoupledProblem, layout_sizes
from morphogen.homogenization.materials import (
    Material,
    bulk_shear,
    isotropic_matrix,
    material_table,
)
from morphogen.homogenization.postprocess import bears
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")


def _half_plane(laws) -> float:
    """The angle ``theta`` whose phase ``exp(i theta)`` centres the eigenvalues of complex
    symmetric laws about the positive real axis."""
    values = np.concatenate([np.linalg.eigvals(law) for law in laws] or [np.empty(0)])
    values = values[np.abs(values) > 0]
    if not values.size:
        return 0.0
    args = np.sort(np.angle(values))
    # the widest gap of the arguments around the circle: the half plane opposite to it
    gaps = np.diff(np.concatenate([args, [args[0] + 2.0 * np.pi]]))
    k = int(np.argmax(gaps))
    if gaps[k] <= np.pi * (1.0 + 1e-12):
        raise ValueError(
            "harmonic laws: the eigenvalues of the laws of the phases must lie in an open "
            "half of the complex plane (a gain medium beside a lossy one, or opposite signs "
            "without losses, have no such problem)"
        )
    centre = args[k] + 0.5 * gaps[k] + np.pi  # the middle of the arc that holds them all
    return float(-centre)


def harmonic_tensor(image: VoxelImage, laws, mat, layout=("potential",), *,
                    tol: float = 1e-8, maxiter: int | None = None):  # fmt: skip
    """The effective complex symmetric tensor of a periodic voxel image whose materials
    have the complex symmetric laws ``laws[m]`` (the components of the ``layout`` of
    fields: 3 x 3 for a potential, 6 x 6 in the Voigt order for a displacement), ``mat``
    the material of each voxel (-1: none); see the module. Returns the tensor and the
    :class:`~morphogen.homogenization.coupled.CoupledProblem` solved (its iterations)."""
    layout = tuple(layout)
    _, nz = layout_sizes(layout)
    laws = np.asarray(laws, dtype=complex).reshape(-1, nz, nz)
    if not np.allclose(laws, np.swapaxes(laws, 1, 2), rtol=1e-10,
                       atol=1e-12 * max(np.abs(laws).max(initial=0.0), 1e-300)):  # fmt: skip
        raise ValueError("harmonic laws: complex symmetric matrices (not Hermitian ones)")
    mat = np.asarray(mat).ravel()
    used = [laws[m] for m in np.unique(mat[mat >= 0])]
    theta = _half_plane(used)
    turned = np.exp(1j * theta) * laws
    real = np.zeros((len(laws), 2 * nz, 2 * nz))
    real[:, :nz, :nz] = turned.real
    real[:, nz:, nz:] = -turned.real
    real[:, :nz, nz:] = real[:, nz:, :nz] = -turned.imag
    for m in np.unique(mat[mat >= 0]):
        if np.linalg.eigvalsh(turned[m].real).min() <= 0:
            raise ValueError(
                "harmonic laws: an anisotropic law whose real part is not definite once "
                "centred with the others (its principal axes of storage and loss differ too "
                "much)"
            )
    problem = CoupledProblem(image, real, layout + layout, mat, tol=tol, maxiter=maxiter,
                             pairs=True)  # fmt: skip
    out = np.zeros((nz, nz), dtype=complex)
    for j in range(nz):
        unit = np.zeros(2 * nz)
        unit[j] = 1.0
        flux = problem.solve(unit).flux
        out[:, j] = flux[:nz] - 1j * flux[nz:]
    out *= np.exp(-1j * theta)
    return 0.5 * (out + out.T), problem


@dataclass
class HarmonicResponse:
    """The effective complex tensors of a sample at angular ``frequencies`` (rad per unit
    time; wavelengths for :func:`effective_index`): ``tensors`` (frequencies x d x d,
    complex symmetric; 6 x 6 in the Voigt order 11 22 33 23 31 12 with engineering shears
    for a stiffness, 3 x 3 for a transport), the ``kind`` of the law (``"stiffness"``,
    ``"conductivity"`` or ``"permittivity"``) and the iterations of the solver at each
    frequency; ``round_off``: the stiffness that it may give to a strain that nothing holds
    (:func:`~morphogen.homogenization.postprocess.free_strains`)."""

    kind: str
    frequencies: np.ndarray
    tensors: np.ndarray
    iterations: np.ndarray
    round_off: float = 0.0

    @property
    def storage(self) -> np.ndarray:
        """The real parts of the tensors (the storage moduli of a stiffness)."""
        return self.tensors.real

    @property
    def loss(self) -> np.ndarray:
        """The imaginary parts of the tensors (the loss moduli of a stiffness)."""
        return self.tensors.imag

    # -- stiffness ---------------------------------------------------------------------

    def _need(self, kind: str) -> None:
        if self.kind != kind:
            raise ValueError(f"a {self.kind} has no such quantity (a {kind} has)")

    @property
    def bulk(self) -> np.ndarray:
        """The complex bulk moduli of the isotropic parts of the stiffnesses."""
        self._need("stiffness")
        c = self.tensors
        return (c[:, :3, :3].sum(axis=(1, 2))) / 9.0

    @property
    def shear(self) -> np.ndarray:
        """The complex shear moduli of the isotropic parts of the stiffnesses."""
        self._need("stiffness")
        c = self.tensors
        d = c[:, 0, 0] + c[:, 1, 1] + c[:, 2, 2]
        o = c[:, 0, 1] + c[:, 0, 2] + c[:, 1, 2]
        s = c[:, 3, 3] + c[:, 4, 4] + c[:, 5, 5]
        return (d - o + 3.0 * s) / 15.0

    def young(self, axis: int = 0) -> np.ndarray:
        """The complex Young's moduli along an axis: ``1 / S*_ii`` of the compliances (zero where
        nothing bears a stress along it: across layers that void separates, without material)."""
        self._need("stiffness")
        stress = np.eye(6)[axis]
        return np.array([1.0 / np.linalg.inv(c)[axis, axis]
                         if bears(c.real, stress, round_off=self.round_off) else 0.0j
                         for c in self.tensors])  # fmt: skip

    @staticmethod
    def loss_factor(modulus) -> np.ndarray:
        """``tan delta``: the loss over the storage of complex moduli (NaN for a zero one)."""
        modulus = np.asarray(modulus)
        with np.errstate(invalid="ignore"):
            return modulus.imag / modulus.real

    # -- transport ---------------------------------------------------------------------

    @property
    def conductivity(self) -> np.ndarray:
        """The effective conductivity tensors (the real parts of ``sigma*``)."""
        self._need("conductivity")
        return self.tensors.real

    @property
    def permittivity(self) -> np.ndarray:
        """The effective permittivity tensors: ``Im(sigma*) / omega`` of a complex
        conductivity; the complex tensors themselves for :func:`effective_index`."""
        if self.kind == "permittivity":
            return self.tensors
        self._need("conductivity")
        return self.tensors.imag / self.frequencies[:, None, None]

    @property
    def index(self) -> np.ndarray:
        """The complex refractive indices ``n + i k`` along the three axes (frequencies x
        3): the square roots of the diagonal of the permittivity tensors (non-magnetic
        media; ``k >= 0``: absorption)."""
        self._need("permittivity")
        diag = np.einsum("nii->ni", self.tensors)
        n = np.sqrt(diag)
        return np.where(n.imag < 0, -n, n)

    @property
    def absorption(self) -> np.ndarray:
        """The absorption coefficients ``4 pi k / lambda`` along the three axes, for the
        wavelengths of :func:`effective_index` (the inverse of their unit)."""
        return 4.0 * np.pi * self.index.imag / self.frequencies[:, None]

    def to_dict(self) -> dict:
        """The response as plain arrays (for JSON) and the scalar :meth:`entries`: the
        ``frequencies`` (``wavelengths`` of a permittivity), the ``storage`` and ``loss``
        parts of the tensors, the ``iterations``; of a conductivity, its ``conductivity``
        and ``permittivity`` tensors; of a permittivity, the ``index``, ``extinction`` and
        ``absorption`` along the axes."""
        name = "wavelengths" if self.kind == "permittivity" else "frequencies"
        out = {"kind": self.kind, name: self.frequencies, "storage": self.storage,
               "loss": self.loss, "iterations": self.iterations}  # fmt: skip
        if self.kind == "conductivity":
            out.update(conductivity=self.conductivity, permittivity=self.permittivity)
        elif self.kind == "permittivity":
            out.update(index=self.index.real, extinction=self.index.imag,
                       absorption=self.absorption)  # fmt: skip
        out.update(self.entries())
        return out

    def entries(self) -> dict[str, float]:
        """Scalar entries for the tables of results, the frequencies numbered from 1:
        of a stiffness ``bulk_storage_1``, ``bulk_loss_1``, ``shear_storage_1``,
        ``shear_loss_1``, ``shear_tan_delta_1``, ``young_storage_1``, ``young_loss_1``
        (along x); of a conductivity ``conductivity_1``, ``permittivity_1`` (the means of
        their diagonals); of a permittivity ``index_1``, ``extinction_1`` (the means of
        ``n`` and ``k``)."""
        out: dict[str, float] = {}
        for i in range(len(self.frequencies)):
            k = i + 1
            if self.kind == "stiffness":
                for name, value in (("bulk", self.bulk[i]), ("shear", self.shear[i]),
                                    ("young", self.young()[i])):  # fmt: skip
                    out[f"{name}_storage_{k}"] = float(value.real)
                    out[f"{name}_loss_{k}"] = float(value.imag)
                out[f"shear_tan_delta_{k}"] = float(self.loss_factor(self.shear[i]))
            elif self.kind == "conductivity":
                out[f"conductivity_{k}"] = float(np.trace(self.conductivity[i]) / 3.0)
                out[f"permittivity_{k}"] = float(np.trace(self.permittivity[i]) / 3.0)
            else:
                out[f"index_{k}"] = float(self.index[i].real.mean())
                out[f"extinction_{k}"] = float(self.index[i].imag.mean())
        return out


#: The kind of the tensors of each harmonic property
KINDS = {
    "dynamic_stiffness": "stiffness",
    "complex_conductivity": "conductivity",
    "refractive_index": "permittivity",
    "wave_attenuation": "waves",
}


def entry_names(prop: str, count: int) -> tuple[str, ...]:
    """The names of the scalar entries (:meth:`HarmonicResponse.entries`, and
    :meth:`~morphogen.homogenization.attenuation.WaveAttenuation.entries` of the waves) of
    a harmonic property (``dynamic_stiffness``, ``complex_conductivity``,
    ``refractive_index``, ``wave_attenuation``) at ``count`` frequencies or wavelengths,
    numbered from 1: the columns of the tables of results and the quantities of the
    statistics of RVE studies."""
    from morphogen.homogenization.attenuation import STEMS

    if prop not in KINDS:
        raise ValueError(f"harmonic property: one of {tuple(KINDS)}, got {prop!r}")
    stems = {
        "stiffness": ("bulk_storage", "bulk_loss", "shear_storage", "shear_loss",
                      "young_storage", "young_loss", "shear_tan_delta"),
        "conductivity": ("conductivity", "permittivity"),
        "permittivity": ("index", "extinction"),
        "waves": STEMS,
    }[KINDS[prop]]  # fmt: skip
    return tuple(f"{stem}_{k}" for k in range(1, int(count) + 1) for stem in stems)


def _frequencies(values, name: str = "frequencies") -> np.ndarray:
    f = np.atleast_1d(np.asarray(values, dtype=float))
    if f.ndim != 1 or not f.size or np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError(f"{name}: positive values")
    return f


def _nothing(kind: str, frequencies: np.ndarray) -> HarmonicResponse:
    """The response of a sample without material: zero at each frequency."""
    n, size = len(frequencies), 6 if kind == "stiffness" else 3
    return HarmonicResponse(kind, frequencies, np.zeros((n, size, size), dtype=complex),
                            np.zeros(n, dtype=int))  # fmt: skip


def _image(image) -> np.ndarray:
    if not isinstance(image, VoxelImage):
        raise TypeError("harmonic homogenization: a periodic VoxelImage (the FFT solver) or a "
                        "TetMesh (finite elements)")  # fmt: skip
    if image.data.dtype.kind not in "iub":
        raise ValueError("homogenization needs an integer phase image")
    return np.asarray(image.data).ravel().astype(np.int64)


def dynamic_stiffness(image: VoxelImage | TetMesh, materials: dict[int, Material], frequencies,
                      *, dtemp: float = 0.0, grains=None, orientations=None, tol: float = 1e-8,
                      maxiter: int | None = None, solver: str = "auto",
                      integration: str = "full") -> HarmonicResponse:  # fmt: skip
    """The effective complex stiffness of a periodic voxel image, or of the conforming mesh
    of a periodic cell (:class:`~morphogen.mesh.tetra.TetMesh`, its grains its own), at the
    angular ``frequencies`` (rad per unit time): the phases with a ``viscoelasticity`` have
    the complex moduli of their Prony series (at the change of temperature ``dtemp`` from
    their reference: their shifted times), the others their elasticity (crystals turned
    by the orientations of their ``grains``). :class:`HarmonicResponse`: the storage and
    loss stiffnesses, the complex bulk, shear and Young's moduli, the loss factors. On a
    mesh: ``solver`` and ``integration`` (``"bbar"``: the mean dilatation of 10-node
    elements, for nearly incompressible phases) of its elastic problem."""
    freqs = _frequencies(frequencies)
    if isinstance(image, TetMesh):
        return _mesh_stiffness(image, materials, freqs, dtemp, tol, maxiter, solver,
                               integration)  # fmt: skip
    phase = _image(image)
    table = material_table(image.data, materials, "elastic", grains=grains,
                           orientations=orientations)  # fmt: skip
    viscous = {}
    for p in table.phases:
        m = materials[p]
        if m.void or m.viscoelasticity is None:
            continue
        rows = np.unique(table.mat[phase == p])
        viscous[p] = (rows[rows >= 0], m)
    if not viscous:
        log.info("dynamic stiffness: no viscoelastic phase, the stiffness is real")
    tensors, errors = np.zeros((freqs.size, 6, 6), dtype=complex), 0.0
    iterations = np.zeros(freqs.size, dtype=int)
    for i, omega in enumerate(freqs):
        laws = table.matrices.astype(complex)
        for rows, m in viscous.values():
            k, g = m.viscoelasticity.complex_moduli(omega, *bulk_shear(m.young, m.poisson), dtemp)
            law = (k - 2.0 * g / 3.0) * isotropic_matrix(1.0, 0.0) + g * isotropic_matrix(0.0, 1.0)
            laws[rows] = law
        tensors[i], problem = harmonic_tensor(image, laws, table.mat, ("displacement",),
                                              tol=tol, maxiter=maxiter)  # fmt: skip
        iterations[i] = problem.iterations
        errors = max(errors, problem.errors())
    return HarmonicResponse("stiffness", freqs, tensors, iterations, errors)


def _transport_laws(image, materials, physics, grains, orientations):
    """The real tensors of the phases of a voxel image for a transport physics (zero where
    a phase has no coefficient for it), one per phase or per grain of an oriented phase,
    on the material indices shared by the physics: (indices of the voxels, tensors)."""
    phase = _image(image)
    if grains is not None:
        grains = np.asarray(grains.data if isinstance(grains, VoxelImage) else grains).ravel()
    return _transport_rows(phase, materials, physics, grains, orientations)


def _transport_rows(phase, materials, physics, grains, orientations):
    """:func:`_transport_laws` of the elements of ``phase`` (voxels, or the elements of a
    mesh), ``grains`` the grain of each."""
    phase = np.asarray(phase).ravel()
    present = [int(p) for p in np.unique(phase)]
    missing = [p for p in present if p not in materials]
    if missing:
        raise ValueError(f"no material for phase(s) {missing}; phases present: {present}")
    oriented = grains is not None and orientations is not None
    if oriented:
        grains = np.asarray(grains).ravel()
    mat = np.full(phase.size, -1, dtype=np.int64)
    tensors = {name: [] for name in physics}
    count = 0
    for p in present:
        m = materials[p]
        if m.void:
            continue
        sel = np.flatnonzero(phase == p)
        turn = oriented and any(m.has(ph) and m.oriented(ph) for ph in physics)
        if turn:
            ids, inverse = np.unique(grains[sel], return_inverse=True)
            mat[sel] = count + inverse
            euler = np.asarray(orientations, dtype=float)[ids]
            n = len(ids)
        else:
            mat[sel] = count
            euler, n = None, 1
        for name in physics:
            if not m.has(name) or m.inert(name):
                tensors[name].append(np.zeros((n, 3, 3)))
            else:
                tensors[name].append(np.asarray(m.matrix(name, euler)).reshape(n, 3, 3))
        count += n
    empty = np.zeros((0, 3, 3))
    return mat, {name: np.concatenate(v) if v else empty for name, v in tensors.items()}


def complex_conductivity(image: VoxelImage | TetMesh, materials: dict[int, Material],
                         frequencies, *, grains=None, orientations=None, tol: float = 1e-8,
                         maxiter: int | None = None,
                         solver: str = "auto") -> HarmonicResponse:  # fmt: skip
    """The effective complex conductivity ``sigma*(omega)`` of a periodic voxel image, or
    of the conforming mesh of a periodic cell, at the angular ``frequencies``: each phase
    has ``sigma* = sigma + i omega eps`` of its ``electrical_conductivity`` and
    ``permittivity`` (either may be missing or zero: a perfect insulator, a conductor
    without polarization). :class:`HarmonicResponse`: the effective conductivity
    ``Re(sigma*)`` and permittivity ``Im(sigma*) / omega`` at each frequency (the
    dispersion of Maxwell, Wagner and Sillars)."""
    freqs = _frequencies(frequencies)
    if isinstance(image, TetMesh):
        if all(p in materials and materials[p].void for p in np.unique(image.phase).tolist()):
            return _nothing("conductivity", freqs)
        problem, mat, parts = _mesh_transport(image, materials, ("electrical", "dielectric"),
                                              solver, tol, maxiter)  # fmt: skip
        tensors = np.zeros((freqs.size, 3, 3), dtype=complex)
        iterations = np.zeros(freqs.size, dtype=int)
        for i, omega in enumerate(freqs):
            laws = parts["electrical"] + 1j * omega * parts["dielectric"]
            tensors[i], iterations[i] = _mesh_tensor(problem, mat, laws)
        return HarmonicResponse("conductivity", freqs, tensors, iterations)
    mat, parts = _transport_laws(image, materials, ("electrical", "dielectric"), grains,
                                 orientations)  # fmt: skip
    sigma, eps = parts["electrical"], parts["dielectric"]
    carried = np.abs(sigma).max(axis=(1, 2), initial=0.0)
    carried = carried + np.abs(eps).max(axis=(1, 2), initial=0.0)
    if len(carried) and np.any(carried == 0):
        dead = np.flatnonzero(carried == 0)
        mat = np.where(np.isin(mat, dead), -1, mat)  # neither conducts nor polarizes: a void
    tensors = np.zeros((freqs.size, 3, 3), dtype=complex)
    iterations = np.zeros(freqs.size, dtype=int)
    for i, omega in enumerate(freqs):
        tensors[i], problem = harmonic_tensor(image, sigma + 1j * omega * eps, mat,
                                              tol=tol, maxiter=maxiter)  # fmt: skip
        iterations[i] = problem.iterations
    return HarmonicResponse("conductivity", freqs, tensors, iterations)


def _indices_of(value, p: int, lengths: np.ndarray) -> np.ndarray:
    """The complex refractive indices of the phase ``p`` at each wavelength (``value``: one
    index, one per wavelength, or a material with a ``refractive_index``)."""
    if isinstance(value, Material):
        if value.refractive_index is None:
            raise ValueError(f"phase {p}: the material has no refractive_index")
        value = value.refractive_index
    n = np.atleast_1d(np.asarray(value, dtype=complex))
    if n.size not in (1, lengths.size):
        raise ValueError(f"indices[{p}]: one index, or one per wavelength")
    return np.broadcast_to(n, lengths.shape)


def effective_index(image: VoxelImage | TetMesh, indices: dict, wavelengths=1.0, *,
                    tol: float = 1e-8, maxiter: int | None = None,
                    solver: str = "auto") -> HarmonicResponse:  # fmt: skip
    """The effective permittivity of a periodic voxel image in the long-wavelength
    (quasi-static) limit of optics: ``indices`` maps each phase to its complex refractive
    index ``n + i k`` (one value, or one per wavelength; ``k > 0``: absorption; or a
    :class:`~morphogen.homogenization.materials.Material` with a ``refractive_index``) and
    the permittivity of each phase is ``(n + i k)^2``. :class:`HarmonicResponse` (its
    ``frequencies`` are the ``wavelengths``): the complex permittivity tensors, the
    refractive indices along the axes and the absorption coefficients ``4 pi k /
    lambda``. Valid while the wavelengths are much longer than the microstructure;
    resonances of its size (photonic bands) are those of :mod:`morphogen.homogenization.
    waves`. A conforming mesh of a periodic cell: its finite elements."""
    lengths = _frequencies(wavelengths, "wavelengths")
    if isinstance(image, TetMesh):
        return _mesh_index(image, indices, lengths, tol, maxiter, solver)
    phase = _image(image)
    present = [int(p) for p in np.unique(phase)]
    missing = [p for p in present if p not in indices]
    if missing:
        raise ValueError(f"no refractive index for phase(s) {missing}")
    values = {p: _indices_of(indices[p], p, lengths) for p in present}
    mat = np.searchsorted(present, phase)
    tensors = np.zeros((lengths.size, 3, 3), dtype=complex)
    iterations = np.zeros(lengths.size, dtype=int)
    for i in range(lengths.size):
        laws = np.array([values[p][i] ** 2 * np.eye(3) for p in present])
        tensors[i], problem = harmonic_tensor(image, laws, mat, tol=tol, maxiter=maxiter)
        iterations[i] = problem.iterations
    return HarmonicResponse("permittivity", lengths, tensors, iterations)


# -- conforming meshes ---------------------------------------------------------------------


def _cocg(apply, precondition, rhs, tol: float, maxiter: int):
    """The conjugate orthogonal conjugate gradient method (van der Vorst & Melissen 1990)
    for a complex symmetric system ``A z = rhs``, preconditioned by a real symmetric
    positive operator ``precondition`` (applied to complex vectors): conjugate gradients
    with the unconjugated product ``u^T v``. Returns (the solution, the iterations, the
    relative residual); without a minimization property it may stall."""
    z = np.zeros_like(rhs)
    norm_b = float(np.linalg.norm(rhs))
    if norm_b == 0.0:
        return z, 0, 0.0
    r = rhs.copy()
    s = precondition(r)
    p = s.copy()
    rho = r @ s  # (unconjugated)
    res, it = 1.0, 0
    for it in range(1, maxiter + 1):  # noqa: B007
        checkpoint()
        q = apply(p)
        curvature = p @ q
        if curvature == 0.0 or not np.isfinite(curvature):
            break
        alpha = rho / curvature
        z += alpha * p
        r -= alpha * q
        res = float(np.linalg.norm(r)) / norm_b
        if res <= tol or not np.isfinite(res):
            break
        s = precondition(r)
        rho_new = r @ s
        if rho == 0.0:
            break
        p = s + (rho_new / rho) * p
        rho = rho_new
    return z, it, res if np.isfinite(res) else float("inf")


def _mesh_tensor(problem, mat: np.ndarray, laws: np.ndarray) -> tuple[np.ndarray, int]:
    """The effective complex symmetric tensor of the mesh of a finite element ``problem``
    (:class:`~morphogen.homogenization.fe.FEElasticProblem` or
    :class:`~morphogen.homogenization.fe.FEThermalProblem` under periodic conditions: its
    mesh without its pores, its periodic reduction, its solvers and its volume), whose
    elements have the complex symmetric laws ``laws[mat[e]]``. The stiffness ``K = K' + i
    K''`` assembles the real and the imaginary parts of the laws alike; turned by the phase
    ``exp(i theta)`` that centres the laws about the real axis, its reduced form has a
    positive definite real part. It is factorized in complex arithmetic (the direct
    solver), or solved by :func:`_cocg` preconditioned by the preconditioner of that real
    part (multigrid; GMRES where it stalls). The fluctuations of the unit macroscopic
    gradients give ``L* = U^T K U / V`` (``U``: the affine fields plus the fluctuations;
    unconjugated: the bilinear form of Hill's lemma, complex symmetric). Returns the tensor
    and the iterations."""
    from morphogen.homogenization.elements import voigt_to_tensor
    from morphogen.homogenization.fe import assemble
    from morphogen.homogenization.solvers import choose_method

    mesh, nd = problem.mesh, problem.nd
    laws = np.asarray(laws, dtype=complex)
    stiffness = (assemble(mesh, nd, mat, np.ascontiguousarray(laws.real), problem.integration)
                 + 1j * assemble(mesh, nd, mat, np.ascontiguousarray(laws.imag),
                                 problem.integration)).tocsr()  # fmt: skip
    t, rep = problem._reduction(("periodic",))
    used = [laws[m] for m in np.unique(mat[mat >= 0])]
    turn = np.exp(1j * _half_plane(used))
    reduced = ((t.T @ stiffness @ t) * turn).tocsr()
    n = reduced.shape[0]
    if problem.regularization > 0 and n:  # (pores: the shift of the real problems)
        shift = problem.regularization * float(np.mean(np.abs(reduced.diagonal())))
        reduced = (reduced + sp.diags(np.full(n, shift))).tocsr()
    if nd == 3:
        units = np.stack([(mesh.nodes @ voigt_to_tensor(np.eye(6)[j], strain=True).T).ravel()
                          for j in range(6)], axis=1)  # fmt: skip
    else:
        units = mesh.nodes.copy()
    method = choose_method(problem.solver_method, n)
    iterations = 0
    if method == "direct":
        lu = spla.splu(reduced.tocsc())

        def solve(b):
            return lu.solve(b), 0
    else:
        real = problem._linear_solver(reduced.real.tocsr(), t, rep)
        inverse = real._precondition

        def precondition(r):
            real_part = inverse(np.ascontiguousarray(r.real))
            return real_part + 1j * inverse(np.ascontiguousarray(r.imag))

        maxiter = problem.maxiter or max(2000, n // 10)

        def solve(b):
            z, it, res = _cocg(reduced.dot, precondition, b, problem.tol, maxiter)
            if res > problem.tol:  # (stalled: GMRES from there)
                operator = spla.LinearOperator(reduced.shape, matvec=precondition, dtype=complex)
                z, _ = spla.gmres(reduced, b, x0=z, rtol=problem.tol, M=operator, restart=60,
                                  maxiter=maxiter)  # fmt: skip
            return z, it

    fields = units.astype(complex)
    for j in range(units.shape[1]):
        w, it = solve(-(t.T @ (stiffness @ units[:, j])) * turn)
        fields[:, j] += t @ w
        iterations += it
    tensor = fields.T @ (stiffness @ fields) / problem.box_volume
    return 0.5 * (tensor + tensor.T), iterations


def _mesh_stiffness(mesh: TetMesh, materials, freqs, dtemp, tol, maxiter, solver,
                    integration) -> HarmonicResponse:  # fmt: skip
    """:func:`dynamic_stiffness` of a conforming mesh: its elastic problem (the
    instantaneous moduli; its pores and its grains), the phases with a viscoelasticity at
    their complex moduli."""
    from morphogen.homogenization.fe import FEElasticProblem

    problem = FEElasticProblem(mesh, materials, "periodic", solver=solver, tol=tol,
                               maxiter=maxiter, integration=integration)  # fmt: skip
    if problem.empty:  # (a sample without material)
        return _nothing("stiffness", freqs)
    viscous = viscous_rows(problem, materials)
    if not viscous:
        log.info("dynamic stiffness: no viscoelastic phase, the stiffness is real")
    tensors = np.zeros((freqs.size, 6, 6), dtype=complex)
    iterations = np.zeros(freqs.size, dtype=int)
    for i, omega in enumerate(freqs):
        laws = complex_laws(problem.table.matrices, viscous, omega, dtemp)
        tensors[i], iterations[i] = _mesh_tensor(problem, problem.mat, laws)
    errors = problem.round_off if problem.has_voids else 0.0
    return HarmonicResponse("stiffness", freqs, tensors, iterations, errors)


def viscous_rows(problem, materials: dict[int, Material]) -> list:
    """The viscoelastic phases of the elastic problem of a mesh (its pores left out): the
    rows of its table of laws that each one holds, with its material."""
    viscous = []
    for p in np.unique(problem.mesh.phase):
        m = materials[int(p)]
        if m.void or m.viscoelasticity is None:
            continue
        rows = np.unique(problem.mat[problem.mesh.phase == p])
        viscous.append((rows[rows >= 0], m))
    return viscous


def complex_laws(matrices: np.ndarray, viscous: list, omega: float, dtemp: float = 0.0):
    """The laws of a table (rows x 6 x 6) at the angular frequency ``omega``, those of its
    ``viscous`` rows (:func:`viscous_rows`) at the complex moduli of their Prony series (at
    the change of temperature ``dtemp``)."""
    laws = np.asarray(matrices).astype(complex)
    for rows, m in viscous:
        k, g = m.viscoelasticity.complex_moduli(omega, *bulk_shear(m.young, m.poisson), dtemp)
        lame = k - 2.0 * g / 3.0
        laws[rows] = lame * isotropic_matrix(1.0, 0.0) + g * isotropic_matrix(0.0, 1.0)
    return laws


def _mesh_transport(mesh: TetMesh, materials, physics, solver, tol, maxiter):
    """The transport problem of a conforming mesh whose phases carry one of ``physics`` at
    least (the others pores), the material of each of its elements (one per phase, or per
    grain of an oriented phase) and its tensors for each physics (zero where a phase lacks
    one): (the problem, the materials of the elements, the tensors)."""
    from morphogen.homogenization.fe import FEThermalProblem

    present = [int(p) for p in np.unique(mesh.phase)]
    missing = [p for p in present if p not in materials]
    if missing:
        raise ValueError(f"no material for phase(s) {missing}; phases present: {present}")

    def carries(m) -> bool:
        return not m.void and any(m.has(ph) and not m.inert(ph) for ph in physics)

    proxies = {p: Material(conductivity=1.0) if carries(materials[p]) else Material(void=True)
               for p in present}  # fmt: skip
    problem = FEThermalProblem(mesh, proxies, "periodic", solver=solver, tol=tol,
                               maxiter=maxiter)  # fmt: skip
    if problem.empty:
        raise ValueError(f"no phase carries {' or '.join(physics)}")
    sub = problem.mesh
    mat, parts = _transport_rows(sub.phase, materials, physics, sub.cell, sub.orientations)
    return problem, mat, parts


def _mesh_index(mesh: TetMesh, indices, lengths, tol, maxiter, solver) -> HarmonicResponse:
    """:func:`effective_index` of a conforming mesh."""
    from morphogen.homogenization.fe import FEThermalProblem

    present = [int(p) for p in np.unique(mesh.phase)]
    missing = [p for p in present if p not in indices]
    if missing:
        raise ValueError(f"no refractive index for phase(s) {missing}")
    values = {p: _indices_of(indices[p], p, lengths) for p in present}
    proxies = {p: Material(conductivity=1.0) for p in present}
    problem = FEThermalProblem(mesh, proxies, "periodic", solver=solver, tol=tol,
                               maxiter=maxiter)  # fmt: skip
    mat = np.searchsorted(present, problem.mesh.phase)
    tensors = np.zeros((lengths.size, 3, 3), dtype=complex)
    iterations = np.zeros(lengths.size, dtype=int)
    for i in range(lengths.size):
        laws = np.array([values[p][i] ** 2 * np.eye(3) for p in present])
        tensors[i], iterations[i] = _mesh_tensor(problem, mat, laws)
    return HarmonicResponse("permittivity", lengths, tensors, iterations)


# -- the relaxation spectrum of a composite -----------------------------------------------


@dataclass
class PronySeries:
    """A relaxation modulus ``M(t) = M_inf + sum_i M_i exp(-t / tau_i)`` fitted to a complex
    modulus ``M*(omega) = M_inf + sum_i M_i i omega tau_i / (1 + i omega tau_i)``
    (:func:`prony_series`): its long-term modulus ``relaxed``, the ``weights`` ``M_i`` and
    the ``times`` ``tau_i`` of its terms, and the largest relative ``error`` of the fit at
    its frequencies."""

    relaxed: float
    weights: np.ndarray
    times: np.ndarray
    error: float

    @property
    def instantaneous(self) -> float:
        """The instantaneous modulus ``M_inf + sum_i M_i``."""
        return float(self.relaxed + self.weights.sum())

    def complex(self, omega) -> np.ndarray:
        """``M*`` at the angular frequencies ``omega``."""
        w = np.asarray(omega, dtype=float)[..., None]
        iwt = 1j * w * self.times
        return self.relaxed + (self.weights * iwt / (1.0 + iwt)).sum(axis=-1)

    def relaxation(self, times) -> np.ndarray:
        """``M(t)`` at ``times``."""
        t = np.asarray(times, dtype=float)[..., None]
        return self.relaxed + (self.weights * np.exp(-t / self.times)).sum(axis=-1)


def prony_series(frequencies, moduli, *, per_decade: int = 3,
                 times=None) -> PronySeries:  # fmt: skip
    """The Prony series of a complex modulus ``moduli`` measured or computed at the angular
    ``frequencies``: its relaxation ``times`` (by default ``per_decade`` per decade from a
    decade beyond the inverse of the highest frequency to a decade beyond that of the
    lowest) and the nonnegative long-term modulus and weights that fit its storage and
    loss moduli best, relative to its magnitude at each frequency (nonnegative least
    squares: a relaxation spectrum, thermodynamically admissible). :class:`PronySeries`:
    with it the composite relaxes in time as its complex moduli say in frequency."""
    freqs = _frequencies(frequencies)
    values = np.asarray(moduli, dtype=complex).reshape(-1)
    if values.size != freqs.size:
        raise ValueError("prony_series: one modulus per frequency")
    if times is None:
        if int(per_decade) < 1:
            raise ValueError("per_decade: one relaxation time per decade at least")
        low, high = np.log10(1.0 / freqs.max()) - 1.0, np.log10(1.0 / freqs.min()) + 1.0
        count = max(int(np.ceil((high - low) * int(per_decade))) + 1, 2)
        times = np.logspace(low, high, count)
    times = np.asarray(times, dtype=float).reshape(-1)
    if not times.size or np.any(times <= 0):
        raise ValueError("prony_series: positive relaxation times")
    iwt = 1j * freqs[:, None] * times[None, :]
    basis = np.concatenate([np.ones((freqs.size, 1)), iwt / (1.0 + iwt)], axis=1)
    scale = np.abs(values)[:, None]
    if np.any(scale == 0):
        raise ValueError("prony_series: moduli that do not vanish")
    rows = np.concatenate([basis.real / scale, basis.imag / scale])
    rhs = np.concatenate([values.real, values.imag]) / np.concatenate([scale, scale]).ravel()
    weights, _ = nnls(rows, rhs, maxiter=50 * rows.shape[1])
    keep = weights[1:] > 1e-12 * max(float(weights.sum()), 1e-300)
    series = PronySeries(float(weights[0]), weights[1:][keep], times[keep], 0.0)
    series.error = _misfit(series, freqs, values)
    if series.relaxed > 0 and series.times.size and series.times.size < freqs.size // 2:
        refined = _refined(series, freqs, values)  # (its times free)
        if refined.error < series.error:
            series = refined
    return series


def _misfit(series: PronySeries, freqs, values) -> float:
    """The largest relative error of a Prony series at the frequencies of the moduli."""
    return float(np.max(np.abs(series.complex(freqs) - values) / np.abs(values)))


def _refined(series: PronySeries, freqs, values) -> PronySeries:
    """A Prony series whose weights and times are fitted together (the logarithms of its
    long-term modulus, weights and times, by Levenberg and Marquardt's method), from the
    terms of the nonnegative least squares: exact for a modulus that is a Prony series of
    as many terms. Then, while some of its terms meet (their times within 0.1 %), fade
    (their share of the modulus below 1e-6 at every frequency) or no longer relax (as
    little from a constant), those are merged, dropped or added to its long-term modulus
    and the rest fitted again, kept if they fit as well (to 1 %, or to 1e-12): a series
    of no more terms than the modulus has, whatever the rounding (with more terms than it
    has, the fit may end with two of them at almost the same time, or one drifting away)."""
    fitted = _levenberg(series, freqs, values)
    while fitted.times.size:
        fewer = _merged(fitted, freqs, values, closeness=1e-3, fading=1e-6)
        if fewer.times.size == fitted.times.size:
            break
        again = _levenberg(fewer, freqs, values)
        if again.error > max(1.01 * fitted.error, 1e-12):
            break
        fitted = again
    return fitted


def _levenberg(series: PronySeries, freqs, values) -> PronySeries:
    """The Prony series of :func:`_refined`, fitted once from ``series``; the terms that
    met (their times within 1e-6) merged, those that faded or stopped relaxing (below
    1e-9) dropped or made elastic."""
    count = series.times.size
    scale = np.abs(values)

    def unpack(x):
        return np.exp(x[0]), np.exp(x[1 : 1 + count]), np.exp(x[1 + count :])

    def residuals(x):
        relaxed, weights, times = unpack(x)
        iwt = 1j * freqs[:, None] * times[None, :]
        r = (relaxed + (weights * iwt / (1.0 + iwt)).sum(axis=1) - values) / scale
        return np.concatenate([r.real, r.imag])

    x0 = np.log(np.concatenate([[series.relaxed], series.weights, series.times]))
    run = least_squares(residuals, x0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=200 * x0.size)  # fmt: skip
    relaxed, weights, times = unpack(run.x)
    raw = PronySeries(float(relaxed), weights, times, 0.0)
    return _merged(raw, freqs, values, closeness=1e-6, fading=1e-9)


def _merged(series: PronySeries, freqs, values, *, closeness: float,
            fading: float) -> PronySeries:  # fmt: skip
    """``series`` with its terms whose times are within ``closeness`` (the difference of
    their logarithms) merged, at the mean of their times weighted by their weights; those
    whose share of the modulus is below ``fading`` at every frequency dropped, and those
    that differ from a constant by less (their times far beyond the lowest frequency)
    added to its long-term modulus."""
    order = np.argsort(series.times)
    merged_w, merged_t = [], []
    for w, tau in zip(series.weights[order], series.times[order], strict=True):
        if merged_t and np.log(tau / merged_t[-1]) < closeness:
            merged_t[-1] = (merged_w[-1] * merged_t[-1] + w * tau) / (merged_w[-1] + w)
            merged_w[-1] += w
        else:
            merged_w.append(w)
            merged_t.append(tau)
    merged_w, merged_t = np.array(merged_w), np.array(merged_t)
    iwt = 1j * freqs[:, None] * merged_t[None, :]
    scale = np.abs(values)[:, None]
    share = (np.abs(merged_w * iwt / (1.0 + iwt)) / scale).max(axis=0, initial=0.0)
    still = (np.abs(merged_w / (1.0 + iwt)) / scale).max(axis=0, initial=0.0)
    slow = still <= fading  # (relaxing below the frequencies: elastic at all of them)
    keep = (share > fading) & ~slow
    relaxed = series.relaxed + float(merged_w[slow].sum())
    out = PronySeries(relaxed, merged_w[keep], merged_t[keep], 0.0)
    out.error = _misfit(out, freqs, values)
    return out


def effective_viscoelasticity(response: HarmonicResponse, *, per_decade: int = 3,
                              density: float | None = None) -> Material:  # fmt: skip
    """The isotropic viscoelastic material of a composite: the Prony series
    (:func:`prony_series`) of the complex bulk and shear moduli of the isotropic parts of
    its effective complex stiffness (:func:`dynamic_stiffness` at frequencies that span the
    relaxation of its phases, three per decade or more), its instantaneous moduli its
    elasticity — a macroscopic law for the structures cut from it, followed in time by
    the loading paths (:class:`~morphogen.homogenization.laws.Viscoelasticity`). Its
    ``fit`` (an attribute of the material): the bulk and shear series and their errors.
    For an anisotropic composite, the series of a component of its stiffness:
    :func:`prony_series`."""
    from morphogen.homogenization.laws import Viscoelasticity

    if response.kind != "stiffness":
        raise ValueError("effective_viscoelasticity: the response of dynamic_stiffness")
    if response.frequencies.size < 2:
        raise ValueError("effective_viscoelasticity: two frequencies at least")
    bulk = prony_series(response.frequencies, response.bulk, per_decade=per_decade)
    shear = prony_series(response.frequencies, response.shear, per_decade=per_decade)
    k0, g0 = bulk.instantaneous, shear.instantaneous
    if not (bulk.relaxed > 0 and shear.relaxed > 0):
        raise ValueError("effective_viscoelasticity: a composite that does not relax to zero "
                         "(a solid; its lowest frequency low enough)")  # fmt: skip
    terms = {name: [(w / series.instantaneous, tau)
                    for w, tau in zip(series.weights, series.times, strict=True)]
             for name, series in (("shear", shear), ("bulk", bulk))}  # fmt: skip
    visco = Viscoelasticity(**{name: v for name, v in terms.items() if v}) if any(
        terms.values()) else None  # fmt: skip
    young = 9.0 * k0 * g0 / (3.0 * k0 + g0)
    poisson = (3.0 * k0 - 2.0 * g0) / (2.0 * (3.0 * k0 + g0))
    out = Material(young=young, poisson=poisson, density=density, viscoelasticity=visco)
    object.__setattr__(out, "fit", {"bulk": bulk, "shear": shear})
    return out
