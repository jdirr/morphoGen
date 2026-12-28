"""Bloch waves in periodic cells: the dispersion of elastic, acoustic and electromagnetic
waves and the band gaps of architected materials (phononic, sonic and photonic crystals).

A Bloch wave ``u(x) = û(x) exp(i k·x)``, ``û`` periodic, is a free vibration of the
periodic medium at the wave vector ``k``. On a cell meshed by tetrahedra (the finite
elements of :mod:`morphogen.homogenization.fe`, 4 or 10 nodes),
``u(x + n∘L) = u(x) exp(i k·(n∘L))`` ties each node of the upper faces to its image on
the lower ones: ``w = T(k) w_masters``, the periodic map of the fluctuations, each of
its weights times the phase of the period between the node and that master. The angular
frequencies ``ω`` are those of the Hermitian problem ``T^H K T φ = ω² T^H M T φ`` (the
stiffness ``K`` and the consistent mass ``M`` of the cell), the lowest found by
shift-invert Arnoldi in complex arithmetic, the wave vectors on threads. Along
the edges of the irreducible Brillouin zone (Γ–X–M–Γ–R for a cubic cell) the bands give
the dispersion; a range between two bands free of waves along the path is a band gap
(complete if the path holds the extrema of the bands, as for most cells of cubic
symmetry).

**Scalar waves.** A field ``u`` that obeys ``div(a grad u) + ω² b u = 0`` has the same
Bloch problem with one unknown per node, the "stiffness" of the coefficient ``a`` and the
"mass" of ``b`` (:func:`scalar_band_structure`). :data:`SCALAR_WAVES` names those of the
materials (:func:`wave_coefficients`):

==============  =======================  ================  ================
waves           field ``u``              ``a``             ``b``
==============  =======================  ================  ================
``acoustic``    pressure of a fluid      ``1 / rho``       ``1 / K``
``shear``       antiplane displacement   ``mu``            ``rho``
``tm``          electric field ``E_z``   ``1 / mu_m``      ``epsilon``
``te``          magnetic field ``H_z``   ``1 / epsilon``   ``mu_m``
==============  =======================  ================  ================

(``rho``: density, ``K``: bulk modulus, ``mu``: shear modulus, ``epsilon``: permittivity,
``mu_m``: magnetic permeability). The antiplane shear waves and the two polarizations of
the electromagnetic waves are those of a medium invariant along the third axis (a cell
one voxel thick) for wave vectors in its plane: the photonic crystals of rods and of
holes. There, the elastic waves polarized in the plane do not mix with the antiplane ones:
``"plane"`` keeps the former alone, whose band gaps the latter hide. In three dimensions
the shear waves are those of the elastic solid (``"elastic"``)
and the electromagnetic waves are vector waves, ``curl(curl H / epsilon) = ω² mu_m H``,
solved by plane waves on the voxels of an image (``"electromagnetic"``,
:mod:`morphogen.homogenization.photonic`): the photonic crystals of spheres, of rods
stacked across each other, of any morphology, and the waves that leave the plane of a
crystal of rods. A phase whose coefficient ``a`` is zero is left out, its boundary free of
flux: the rigid scatterers of a sonic crystal (``1 / rho = 0``), the perfect conductors of
``te`` waves. At long wavelengths the first band is that of the homogenized medium, ``ω² =
k . a* . k / <b>`` (:func:`long_wavelength_speeds`: Wood's law for the sound of mixtures,
the effective index of a photonic crystal).

**Plates.** A plate periodic in its plane, its faces free, has Bloch waves along its plane
only: its cell through its whole thickness, periodic along ``x`` and ``y``
(:func:`plate_band_structure`), along the edges of a two-dimensional Brillouin zone
(Γ–X–M–Γ). They are the guided waves of the plate, those of Lamb and the shear horizontal
ones of a homogeneous plate, folded into the zone and scattered by its structure: the band
gaps of phononic plates (holes, inclusions, the local resonances of pillars). A laminate,
its layers homogeneous, has them in closed form along its thickness: :func:`laminate_waves`
solves them by semi-analytical finite elements across it (``u = U(z) exp(i k.x)``), exact
to its discretization, folded into the zone of a cell when given its periods; at long
wavelengths the lowest bands are the waves of the homogenized plate
(:func:`~morphogen.homogenization.plates.plate_waves`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.special import roots_jacobi, roots_legendre

from morphogen._sparse import spd_lu
from morphogen.homogenization.fe import FEElasticProblem, FEThermalProblem, periodic_map
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import (
    TET_EDGES,
    TetMesh,
    corner_gradients,
    edge_deviations,
    jacobian_ratios,
    tet_volumes,
)
from morphogen.settings import without_blas_threads

#: Corners of the Brillouin zone of an orthorhombic cell, in units of ``pi / L`` per axis.
POINTS = {
    "G": (0.0, 0.0, 0.0),
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
    "M": (1.0, 1.0, 0.0),
    "R": (1.0, 1.0, 1.0),
}


#: The default path of the Brillouin zone of a plate (in its plane)
PLATE_PATH = ("G", "X", "M", "G")


#: The scalar waves of the materials: the field, and the coefficients ``a`` and ``b`` of
#: ``div(a grad u) + ω² b u = 0`` (see :func:`wave_coefficients`)
SCALAR_WAVES = {
    "acoustic": ("pressure", "1 / density", "1 / bulk modulus"),
    "shear": ("antiplane displacement", "shear modulus", "density"),
    "tm": ("electric field along the axis", "1 / permeability", "permittivity"),
    "te": ("magnetic field along the axis", "1 / permittivity", "permeability"),
}

#: The scalar waves of a medium invariant along the third axis, for wave vectors in its
#: plane; in three dimensions: ``"elastic"`` and ``"electromagnetic"``
PLANE_WAVES = ("shear", "tm", "te")

#: The waves of :func:`band_structure`
WAVES = ("elastic", "plane", *SCALAR_WAVES, "electromagnetic")

#: The components of the displacement of the waves of a solid: all of them, or, in the plane
#: of a cell invariant along the third axis, those of the waves polarized in it (plane
#: strain) and of the antiplane shear waves, which do not mix with them
DISPLACEMENTS = {"elastic": (0, 1, 2), "plane": (0, 1), "shear": (2,)}


def _monomial_integral(exponents) -> float:
    """``∫ λ0^a λ1^b λ2^c λ3^d dV / V`` over a tetrahedron (barycentric coordinates)."""
    num = 6.0 * math.prod(math.factorial(int(a)) for a in exponents)
    return num / math.factorial(int(sum(exponents)) + 3)


def _p2_mass() -> np.ndarray:
    """Consistent mass matrix of the 10-node tetrahedron over its volume (corners, then
    the mid-edge nodes in ``TET_EDGES`` order)."""
    shapes = []
    for i in range(4):  # λi (2 λi - 1)
        two = [0, 0, 0, 0]
        two[i] = 2
        one = [0, 0, 0, 0]
        one[i] = 1
        shapes.append({tuple(two): 2.0, tuple(one): -1.0})
    for a, b in TET_EDGES:  # 4 λa λb
        e = [0, 0, 0, 0]
        e[a] += 1
        e[b] += 1
        shapes.append({tuple(e): 4.0})
    m = np.zeros((10, 10))
    for i, j in product(range(10), range(10)):
        m[i, j] = sum(
            ci * cj * _monomial_integral(np.add(ei, ej))
            for ei, ci in shapes[i].items()
            for ej, cj in shapes[j].items()
        )
    return m


#: Consistent mass matrices of the 4- and 10-node tetrahedra over their volume.
MASS = {1: (np.ones((4, 4)) + np.eye(4)) / 20.0, 2: _p2_mass()}


def _seventh_rule() -> tuple[np.ndarray, np.ndarray]:
    """A rule of the tetrahedron exact to degree 7 (barycentric coordinates, weights of
    sum 1): Stroud's conical product of Gauss-Jacobi rules of four points, the product of
    the shapes of a curved 10-node element by its Jacobian (degrees 4 and 3)."""
    x1, w1 = roots_jacobi(4, 2.0, 0.0)  # (1 - u)^2
    x2, w2 = roots_jacobi(4, 1.0, 0.0)  # (1 - v)
    x3, w3 = roots_legendre(4)
    u, v, w = 0.5 * (1.0 + x1), 0.5 * (1.0 + x2), 0.5 * (1.0 + x3)
    a, b, c = np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij")
    a, b, c = a.ravel(), b.ravel(), c.ravel()
    x = u[a]
    y = v[b] * (1.0 - u[a])
    z = w[c] * (1.0 - u[a]) * (1.0 - v[b])
    weights = w1[a] * w2[b] * w3[c] / 64.0 * 6.0  # (1/8)(1/4)(1/2), over the volume 1/6
    return np.column_stack([1.0 - x - y - z, x, y, z]), weights


_SEVENTH = _seventh_rule()


def _p2_shapes(bary: np.ndarray) -> np.ndarray:
    """The shapes of the 10-node tetrahedron at points of barycentric coordinates
    (points x 10: corners, then the mid-edge nodes in ``TET_EDGES`` order)."""
    corners = bary * (2.0 * bary - 1.0)
    mids = 4.0 * bary[:, TET_EDGES[:, 0]] * bary[:, TET_EDGES[:, 1]]
    return np.concatenate([corners, mids], axis=1)


def _curved_masses(mesh: TetMesh, chosen: np.ndarray) -> np.ndarray:
    """The consistent mass matrices of unit density (elements x 10 x 10) of curved 10-node
    elements, by a rule exact for them (the shapes times the Jacobian, degree 7)."""
    points, weights = _SEVENTH
    shapes = _p2_shapes(points)
    outer = np.einsum("g,ga,gb->gab", weights, shapes, shapes)
    out = np.empty((chosen.size, 10, 10))
    for start in range(0, chosen.size, 2048):  # (the ratios of 64 points by blocks)
        part = chosen[start : start + 2048]
        elements = mesh.elements[part]
        ratios = jacobian_ratios(corner_gradients(mesh.nodes, elements),
                                 edge_deviations(mesh.nodes, elements), points)  # fmt: skip
        volume = np.abs(tet_volumes(mesh.nodes, elements))
        out[start : start + part.size] = np.einsum("eg,gab->eab", ratios * volume[:, None], outer)
    return out


def mass_matrix(mesh: TetMesh, density) -> sp.csr_matrix:
    """Consistent mass matrix (nodes x nodes) of a tetrahedral mesh, ``density`` the
    density of each element; curved 10-node elements by a rule exact for them."""
    ref = MASS[mesh.order]
    e = mesh.elements
    m = e.shape[1]
    rows = np.repeat(e, m, axis=1).ravel()
    cols = np.tile(e, (1, m)).ravel()
    density = np.asarray(density, dtype=float)
    vals = (density * np.abs(tet_volumes(mesh.nodes, e)))[:, None] * ref.ravel()
    if mesh.order == 2 and mesh.curved:
        dev = np.abs(edge_deviations(mesh.nodes, e)).max(axis=(1, 2))
        scale = np.abs(tet_volumes(mesh.nodes, e)) ** (1.0 / 3.0)
        chosen = np.flatnonzero(dev > 1e-10 * scale)
        vals[chosen] = (density[chosen, None, None] * _curved_masses(mesh, chosen)).reshape(
            chosen.size, -1
        )
    return sp.csr_matrix((vals.ravel(), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))


def voxel_tet_mesh(image: VoxelImage, phases=None) -> TetMesh:
    """Six tetrahedra per voxel of an image (the Kuhn triangulation of its grid, whose
    opposite faces match), each with the phase of its voxel; ``phases``: those kept (the
    solid of a lattice, say)."""
    from morphogen.mesh.conforming import background_mesh

    lower = np.asarray(image.origin, dtype=float)
    upper = lower + image.size
    nodes, tets, _, _ = background_mesh(image.shape, lower, upper)
    phase = np.tile(np.asarray(image.data).ravel(), 6)  # six blocks of all the cubes
    mesh = TetMesh(nodes, tets, phase, lower, upper, periodic=bool(image.periodic))
    return mesh.subset(phases) if phases is not None else mesh


def brillouin_path(size, path=("G", "X", "M", "G", "R"), points: int = 12):
    """Wave vectors along the segments between the corners ``path`` (names of
    :data:`POINTS` or points in units of ``pi / L``) of the Brillouin zone of a cell of
    edges ``size``, ``points`` per segment: the wave vectors (n x 3), their distance along
    the path and the positions and names of the corners."""
    size = np.asarray(size, dtype=float)
    names = [("Γ" if p == "G" else p) if isinstance(p, str) else str(tuple(p)) for p in path]
    corners = [
        np.asarray(POINTS[p] if isinstance(p, str) else p, dtype=float) * np.pi / size for p in path
    ]
    ks, dist = [corners[0]], [0.0]
    labels = [(0.0, names[0])]
    for a, b, name in zip(corners[:-1], corners[1:], names[1:], strict=True):
        start, length = dist[-1], float(np.linalg.norm(b - a))
        for t in np.linspace(0.0, 1.0, int(points) + 1)[1:]:
            ks.append(a + t * (b - a))
            dist.append(start + t * length)
        labels.append((dist[-1], name))
    return np.array(ks), np.array(dist), labels


@dataclass
class BandStructure:
    """The angular frequencies (``frequencies``: wave vectors x bands, increasing) of
    the Bloch waves at the ``wavevectors``, their ``distance`` along the path and the
    positions and names of its corners (``labels``)."""

    wavevectors: np.ndarray
    distance: np.ndarray
    frequencies: np.ndarray
    labels: list

    def gaps(self, relative: float = 1e-3) -> list[tuple[int, float, float]]:
        """The band gaps along the path: ``(n, low, high)`` between the bands ``n`` and
        ``n + 1`` (counted from 1), wider than ``relative`` times their mid-frequency."""
        out = []
        for n in range(self.frequencies.shape[1] - 1):
            low, high = float(self.frequencies[:, n].max()), float(self.frequencies[:, n + 1].min())
            if high - low > relative * 0.5 * (high + low):
                out.append((n + 1, low, high))
        return out

    def normalized(self, length: float, speed: float) -> np.ndarray:
        """The frequencies in units of ``2 pi speed / length`` (``ω L / 2π c``)."""
        return self.frequencies * length / (2.0 * np.pi * speed)

    def plot(self, ax=None, *, scale: float = 1.0, ylabel: str = "ω"):
        """Draw the bands (times ``scale``) along the path with its corners and the band
        gaps shaded (matplotlib, without pyplot); returns the axes (``ax.figure.savefig``)."""
        if ax is None:
            from morphogen.viz.figures import _figure

            ax = _figure(5.0, 4.0).subplots()
        for _, low, high in self.gaps():
            ax.axhspan(low * scale, high * scale, color="0.88", lw=0)
        for position, _ in self.labels:
            ax.axvline(position, color="0.6", lw=0.6)
        ax.plot(self.distance, self.frequencies * scale, color="C0", lw=1.2)
        if self.labels:
            ax.set_xticks([d for d, _ in self.labels], [n for _, n in self.labels])
        ax.set_xlim(self.distance[0], self.distance[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_ylabel(ylabel)
        return ax


def _scalar(value, name: str, phase) -> float:
    """An isotropic coefficient of a material for the scalar waves."""
    if value is None:
        raise ValueError(f"waves: give the {name} of phase {phase}")
    if isinstance(value, tuple):
        raise ValueError(f"waves: an isotropic {name} (phase {phase})")
    return float(value)


def wave_coefficients(waves: str, materials: dict[int, Material]) -> tuple[dict, dict]:
    """The coefficients ``a`` and ``b`` of each phase for the scalar ``waves`` of
    :data:`SCALAR_WAVES`, from the materials: their ``density`` and elastic moduli
    (``acoustic``: the pressure waves of fluids, of bulk modulus ``K``; ``shear``:
    antiplane shear waves), or their ``permittivity`` and ``permeability`` (``tm``,
    ``te``; a permeability left out is that of the units, 1). Voids are left out; give
    the coefficients themselves to :func:`scalar_band_structure` for the phases that the
    materials do not describe (a fluid has no shear modulus)."""
    if waves not in SCALAR_WAVES:
        raise ValueError(f"waves: one of {WAVES}, got {waves!r}")
    a, b = {}, {}
    for phase, m in materials.items():
        if m.void:
            a[phase] = b[phase] = 0.0
            continue
        if waves in ("acoustic", "shear"):
            density = _scalar(m.density, "density", phase)
            if m.young is None:
                raise ValueError(f"waves: isotropic elastic moduli (phase {phase})")
            lam, mu = m.lame
            if waves == "acoustic":
                a[phase], b[phase] = 1.0 / density, 1.0 / (lam + 2.0 * mu / 3.0)
            else:
                a[phase], b[phase] = mu, density
        else:
            eps = _scalar(m.permittivity, "permittivity", phase)
            mu = 1.0 if m.permeability is None else _scalar(m.permeability, "permeability", phase)
            if not (eps > 0.0 and mu > 0.0):
                raise ValueError(f"waves: positive permittivity and permeability (phase {phase})")
            a[phase], b[phase] = (1.0 / mu, eps) if waves == "tm" else (1.0 / eps, mu)
    return a, b


def electromagnetic_coefficients(materials: dict[int, Material]) -> tuple[dict, dict]:
    """The permittivity and the permeability of each phase for the electromagnetic waves
    (numbers, or 3 x 3 tensors in the axes of the cell), from the materials: their
    ``permittivity`` and ``permeability`` (left out: that of the units, 1). A void holds
    no wave in the scalar problems; here every phase carries the field: give the vacuum
    its permittivity."""
    eps, mu = {}, {}
    for phase, m in materials.items():
        if m.void or m.permittivity is None:
            raise ValueError(
                f"waves: give the permittivity of phase {phase} (1 for the vacuum: every phase "
                "carries the electromagnetic field)"
            )
        eps[phase] = (
            np.array(m.permittivity) if isinstance(m.permittivity, tuple) else m.permittivity
        )
        value = 1.0 if m.permeability is None else m.permeability
        mu[phase] = np.array(value) if isinstance(value, tuple) else value
    return eps, mu


def _default_path(sample, path):
    """The path of a cell when none is given: Γ–X–M–Γ in the plane of a cell one voxel
    thick, Γ–X–M–Γ–R otherwise."""
    if path is not None:
        return path
    planar = isinstance(sample, VoxelImage) and sample.shape[2] == 1
    return ("G", "X", "M", "G") if planar else ("G", "X", "M", "G", "R")


def _check_plane(sample, path, points: int, waves: str) -> None:
    """The waves of a medium invariant along the third axis: a cell that does not vary
    along it, and wave vectors in its plane."""
    other = "'elastic'" if waves in DISPLACEMENTS else "'electromagnetic'"
    if isinstance(sample, VoxelImage) and sample.shape[2] > 1:
        data = np.asarray(sample.data)
        if np.any(data != data[:, :, :1]):
            raise ValueError(
                f"waves {waves!r}: those of a cell invariant along z (one voxel thick); the "
                f"waves of a three-dimensional cell: {other}"
            )
    if isinstance(path, np.ndarray) and path.ndim == 2:
        ks = np.asarray(path, dtype=float)
    else:
        ks, _, _ = brillouin_path(sample.size, path, points)
    if np.any(np.abs(ks[:, 2]) > 1e-12 * max(float(np.abs(ks).max()), 1e-300)):
        raise ValueError(
            f"waves {waves!r}: wave vectors in the plane x-y of the cell (a path such as G X M "
            f"G); the waves that leave it: {other}"
        )


def _wave_mesh(sample, order: int, phases) -> TetMesh:
    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if int(order) == 2:
        return mesh.quadratic().straight()  # the mass matrices are those of straight edges
    if int(order) == 1:
        return mesh.linear()
    raise ValueError("order: 1 or 2")


def _path(mesh: TetMesh, path, points: int):
    if isinstance(path, np.ndarray) and path.ndim == 2:
        ks = np.asarray(path, dtype=float)
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ks, axis=0), axis=1))])
        return ks, dist, []
    return brillouin_path(mesh.size, path, points)


def _bloch_map(mesh: TetMesh, axes=(0, 1, 2)) -> tuple[sp.csr_matrix, np.ndarray]:
    """The periodic map of a cell along ``axes`` and the periods between each node and each
    of its masters (interpolated ones included), for :func:`_bloch_operator`."""
    t, masters, _ = periodic_map(mesh, axes)
    t = t.tocsr()
    rows = np.repeat(np.arange(t.shape[0]), np.diff(t.indptr))
    delta = mesh.nodes[rows] - mesh.nodes[masters[t.indices]]
    return t, np.rint(delta / mesh.size) * mesh.size


def _bloch_operator(t: sp.csr_matrix, periods: np.ndarray, k, nd: int) -> sp.csr_matrix:
    """``T(k)``: the periodic map of :func:`_bloch_map`, each weight times the phase of the
    period between its node and its master, for ``nd`` unknowns per node."""
    tk = sp.csr_matrix((t.data * np.exp(1j * (periods @ k)), t.indices, t.indptr), shape=t.shape)
    return sp.kron(tk, sp.identity(nd), format="csr") if nd > 1 else tk


#: The cgroup files of the memory allowed to the process and of the memory it uses (v2,
#: then v1): containers and the jobs of clusters run under such a limit, below the free
#: memory of their machine
_CGROUP_MEMORY = (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                  ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                   "/sys/fs/cgroup/memory/memory.usage_in_bytes"))  # fmt: skip


def _cgroup_room() -> float | None:
    """The bytes left under the memory limit of the cgroup of the process, where it has one
    (none: no limit, or no such files)."""
    for limit_file, usage_file in _CGROUP_MEMORY:
        try:
            with open(limit_file) as stream:
                limit = stream.read().strip()
            with open(usage_file) as stream:
                usage = float(stream.read().strip())
        except (OSError, ValueError):
            continue
        if limit == "max" or not limit.isdigit() or float(limit) >= 2.0**60:
            return None  # (no limit)
        return max(float(limit) - usage, 0.0)
    return None


def _free_memory() -> float | None:
    """Bytes of physical memory available where the system tells them (Linux), within the
    limit of the cgroup of the process if it has one."""
    try:
        free = float(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        free = None
    room = _cgroup_room()
    if room is None:
        return free
    return room if free is None else min(free, room)


def _factor_bytes(lu, itemsize: int = 16) -> float:
    """The bytes of a sparse LU factorization of SciPy: the values that its supernodes store
    (``nnz``, the zeros of their blocks included, of ``itemsize`` bytes) and their indices,
    read without the copies that its ``L`` and ``U`` would make."""
    return float(lu.nnz) * (int(itemsize) + 4)


def _threads(count: int, nbytes: float) -> int:
    """The threads of the wave vectors left: as many as those of the computation
    (:func:`morphogen.settings.workers`) and as half the free memory allows, each taking
    twice the bytes of a factorization (its work in SuperLU and the matrices of its wave
    vector; 2 GB when the system does not tell its free memory)."""
    from morphogen import settings

    cores = settings.workers()
    cores = (os.cpu_count() or 1) if cores < 0 else cores
    free = _free_memory()
    budget = 0.5 * free if free is not None else 2e9
    return max(1, min(int(count), int(cores), int(budget // max(2.0 * nbytes, 1.0))))


def _over_wavevectors(solver, data: dict, ks) -> list:
    """``solver(data, k)`` at each wave vector of ``ks``, in their order (``solver``
    returning ``(result, bytes of its factorization)``): the first alone, whose
    factorization bounds the memory, the others on threads — as many as those of the
    computation and the memory allow (:func:`_threads`), SuperLU and ARPACK leaving the
    interpreter while they compute —, the linear algebra of NumPy on one thread for all.
    The results do not depend on the threads (each wave vector alone, from the same
    starting vector)."""
    from concurrent.futures import ThreadPoolExecutor

    from morphogen.settings import blas_on_one_thread
    from morphogen.stopping import checkpoint

    ks = [np.asarray(k, dtype=float) for k in ks]
    if not ks:
        return []
    with blas_on_one_thread():
        first, nbytes = solver(data, ks[0])
        rest = ks[1:]
        threads = _threads(len(rest), nbytes) if len(rest) > 1 else 1
        if threads <= 1:
            out = [first]
            for k in rest:
                checkpoint()
                out.append(solver(data, k)[0])
            return out
        with ThreadPoolExecutor(threads) as pool:
            futures = [pool.submit(solver, data, k) for k in rest]
            try:
                out = [first]
                for future in futures:
                    out.append(future.result()[0])
                    checkpoint()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    return out


def _displacements(matrix, waves: str):
    """The block of a matrix of the displacements of the nodes (three per node) of the
    components of the ``waves`` (:data:`DISPLACEMENTS`)."""
    components = DISPLACEMENTS[waves]
    if len(components) == 3:
        return matrix
    dofs = (3 * np.arange(matrix.shape[0] // 3)[:, None] + np.asarray(components)).ravel()
    return matrix.tocsr()[dofs][:, dofs]


#: How far below the lowest Bloch eigenvalue the shift may be, over the range of the values
#: asked, and where it is brought if it is farther
_FAR, _NEAR = 4.0, 0.05


def _band_at(data: dict, k) -> tuple[np.ndarray, float]:
    """The lowest Bloch frequencies of a cell at the wave vector ``k`` (:func:`_bands`)
    and the bytes of the factorization of its shifted matrix."""
    tn = _bloch_operator(data["t"], data["periods"], k, data["nd"])
    sigma, n = data["sigma"], data["bands"]
    kc = _hermitian(tn.getH() @ data["stiffness"] @ tn)
    mc = _hermitian(tn.getH() @ data["mass"] @ tn)
    size = kc.shape[0]
    if n + 4 > size - 2:  # (too few unknowns for ARPACK: all the values)
        values = eigh(kc.toarray(), mc.toarray(), eigvals_only=True)[:n]
        return np.sqrt(np.clip(values, 0.0, None)), 32.0 * size * size
    # the shift below zero: the matrix Hermitian positive definite, its pivots on the diagonal
    # in the minimum degree ordering of A + A^H (a quarter of the fill of SuperLU's default
    # ordering; partial pivoting took 1.4 times the fill on plate cells)
    lu = spd_lu(kc - sigma * mc)
    values = _lowest_values(kc, mc, lu, sigma, n)
    return np.sqrt(np.clip(values, 0.0, None)), _factor_bytes(lu)


def _lowest_values(kc, mc, lu, sigma: float, n: int) -> np.ndarray:
    """The ``n`` lowest eigenvalues of ``kc x = value mc x``, all above ``sigma``, from the
    factors ``lu`` of ``kc - sigma mc``.

    The Arnoldi iterations of ARPACK run in complex arithmetic (it has no Lanczos for complex
    Hermitian matrices; its symmetric one on their real form, of twice the size and each
    frequency twice, took 1.8 to 4 times as long). The space that they build from one vector
    holds one combination of the modes of a repeated frequency (the modes of ``k`` and ``-k``,
    or the images of a wave folded into the zone, alike at its corners; the translations at
    ``k = 0``): their other copies enter it by the round-off alone, and may not in time. They
    are looked for among the vectors orthogonal to the modes found. A shift much farther from
    the values than their range (that of the elements of a light phase, which the frequencies
    of a heavy one ignore) makes their inverses alike: it is then brought nearer."""
    size = kc.shape[0]

    def nearest(lu, sigma):
        inverse = LinearOperator(kc.shape, matvec=lu.solve, dtype=complex)
        values, vectors = eigs(kc, n + 4, mc, sigma=sigma, OPinv=inverse,
                               ncv=min(size, max(2 * n + 9, 40)), v0=_start(size))  # fmt: skip
        return np.sort(values.real), vectors

    values, vectors = nearest(lu, sigma)
    lowest = min(float(values[0]), 0.0)
    span = float(values[-1]) - lowest
    if lowest - sigma > _FAR * span > 1e-9 * abs(sigma):
        near = lowest - _NEAR * span
        other = spd_lu(kc - near * mc)
        if np.all(other.U.diagonal().real > 0.0):
            lu, sigma = other, near
            values, vectors = nearest(lu, sigma)
    lengths, turns = eigh(vectors.conj().T @ (mc @ vectors))  # their span, orthonormal
    kept = lengths > 1e-10 * lengths[-1]
    basis = vectors @ (turns[:, kept] / np.sqrt(lengths[kept]))
    while len(values) < 2 * n + 8:
        missed = _missed_value(mc, lu, sigma, basis, values[n - 1])
        if missed is None:
            break
        values = np.sort(np.append(values, missed[0]))
        basis = np.column_stack([basis, missed[1]])
    return values[:n]


def _missed_value(mc, lu, sigma: float, basis: np.ndarray, last: float, steps: int = 200):
    """The lowest eigenvalue and its vector among the vectors orthogonal (for ``mc``) to
    ``basis``, where it is below ``last``; None otherwise: Lanczos's iterations, stopped as soon
    as their highest value, that of the inverse, is known well enough to tell."""
    size = mc.shape[0]
    weighted = (mc @ basis).conj().T

    def apart(x, vectors, duals):
        for _ in range(2):
            x = x - vectors @ (duals @ x)
        return x

    limit = (1.0 / (last - sigma)) * (1.0 + 1e-8)
    q = lu.solve(mc @ np.random.default_rng(1).standard_normal(2 * size).view(complex))
    q = apart(q, basis, weighted)
    q /= np.sqrt(np.vdot(q, mc @ q).real)
    space, duals = np.empty((size, 0), dtype=complex), np.empty((0, size), dtype=complex)
    diagonal, beside = [], []
    for _ in range(min(steps, size - basis.shape[1])):
        dual = mc @ q
        space, duals = np.column_stack([space, q]), np.vstack([duals, dual.conj()])
        w = lu.solve(dual)
        diagonal.append(np.vdot(dual, w).real)
        w = apart(apart(w, basis, weighted), space, duals)
        norm = np.sqrt(max(np.vdot(w, mc @ w).real, 0.0))
        inverses, shapes = eigh_tridiagonal(diagonal, beside)
        top, error = inverses[-1], norm * abs(shapes[-1, -1])
        if top + error <= limit and error <= 1e-2 * top:
            return None
        if top > limit and error <= 1e-10 * top:
            break
        if norm <= 1e-14 * top:
            break
        beside.append(norm)
        q = w / norm
    if top <= limit:
        return None
    x = space @ shapes[:, -1]
    return sigma + 1.0 / top, x / np.sqrt(np.vdot(x, mc @ x).real)


def _bands(stiffness, mass, mesh: TetMesh, nd: int, ks, bands: int, axes=(0, 1, 2)) -> np.ndarray:
    """The lowest Bloch frequencies of the matrices of a cell (``nd`` unknowns per node)
    at the wave vectors ``ks``, periodic along ``axes`` (those of the plane of a plate,
    its faces free): a factorization per wave vector, the wave vectors on threads
    (:func:`_over_wavevectors`)."""
    t, periods = _bloch_map(mesh, axes)
    scale = float(np.median(stiffness.diagonal()) / np.median(mass.diagonal()))
    n = int(bands)
    if not 0 < n < t.shape[1] * nd:
        raise ValueError(
            f"band_structure: between 1 and {t.shape[1] * nd - 1} bands (the unknowns of the "
            f"cell, less one), got {n}"
        )
    data = {"stiffness": stiffness.tocsr(), "mass": mass.tocsr(), "t": t, "periods": periods,
            "nd": int(nd), "bands": n, "sigma": -1e-6 * scale}  # fmt: skip
    rows = _over_wavevectors(_band_at, data, ks)
    return np.array(rows, dtype=float).reshape(len(rows), n)


def scalar_band_structure(
    sample,
    stiffness: dict[int, float],
    mass: dict[int, float],
    path=("G", "X", "M", "G", "R"),
    *,
    bands: int = 8,
    points: int = 12,
    order: int = 2,
    phases=None,
) -> BandStructure:
    """The lowest ``bands`` Bloch frequencies of the scalar waves ``div(a grad u) + ω² b
    u = 0`` of a periodic cell (mesh or voxel image, as :func:`band_structure`): ``a``
    the ``stiffness`` coefficient of each phase and ``b`` its ``mass`` coefficient (the
    table of the module: acoustic, antiplane shear and electromagnetic waves). The phases
    whose ``a`` is zero are left out (rigid scatterers), their boundaries free of flux."""
    mesh = _wave_mesh(sample, order, phases)
    present = sorted({int(p) for p in mesh.phase})
    missing = [p for p in present if p not in stiffness or p not in mass]
    if missing:
        raise ValueError(f"scalar_band_structure: no coefficients for phase(s) {missing}")
    bad = [p for p in present if stiffness[p] < 0.0 or (stiffness[p] > 0.0 and not mass[p] > 0.0)]
    if bad:
        raise ValueError(
            f"scalar_band_structure: positive coefficients (a >= 0, b > 0) for phase(s) {bad}"
        )
    mats = {
        p: Material(conductivity=float(stiffness[p])) if stiffness[p] > 0.0 else Material(void=True)
        for p in present
    }
    problem = FEThermalProblem(mesh, mats, bc="periodic")
    if problem.empty:
        raise ValueError("scalar_band_structure: no phase carries the waves")
    mesh = problem.mesh
    weight = np.array([mass[int(p)] for p in mesh.phase], dtype=float)
    ks, dist, labels = _path(mesh, path, points)
    matrix = problem._stiffness().tocsr()
    freqs = _bands(matrix, mass_matrix(mesh, weight), mesh, 1, ks, bands)
    return BandStructure(ks, dist, freqs, labels)


def long_wavelength_speeds(
    sample, stiffness: dict[int, float], mass: dict[int, float], **options
) -> dict:
    """The speeds of the scalar waves of a periodic cell at long wavelengths, those of the
    homogenized medium: ``c_i = sqrt(a*_ii / <b>)`` along each axis, with the effective
    tensor ``a*`` of the coefficient ``a`` (a conduction problem: the FFT solver of a
    voxel image, finite elements on a mesh) and the mean of ``b`` (over the whole cell,
    the phases left out included: they hold no wave). Returns ``"tensor"`` (``a*``, 3 x
    3), ``"mass"`` (``<b>``) and ``"speeds"`` (3,). For the sound of a mixture of fluids
    this is Wood's law (``1 / K* = <1 / K>``) with the effective density ``(a*)^-1``; for
    light, ``c / n*``. ``options``: those of :func:`~morphogen.homogenization.apparent.
    make_problem`."""
    from morphogen.analysis import phase_fractions
    from morphogen.homogenization.apparent import conductivity_tensor, make_problem

    mats = {
        p: Material(conductivity=float(a)) if a > 0.0 else Material(void=True)
        for p, a in stiffness.items()
    }
    problem = make_problem(sample, mats, "thermal", "periodic", **options)
    tensor, _ = conductivity_tensor(problem)
    if isinstance(sample, VoxelImage):
        fractions = phase_fractions(sample)
    else:
        volumes = np.abs(sample.volumes())
        fractions = {
            int(p): float(volumes[sample.phase == p].sum() / np.prod(sample.size))
            for p in np.unique(sample.phase)
        }
    mean = float(sum(f * mass[p] for p, f in fractions.items() if stiffness.get(p, 0.0) > 0.0))
    return {"tensor": tensor, "mass": mean, "speeds": np.sqrt(np.diag(tensor) / mean)}


def band_structure(
    sample,
    materials: dict[int, Material],
    path=None,
    *,
    bands: int = 12,
    points: int = 12,
    order: int = 2,
    phases=None,
    waves: str = "elastic",
    coarsen: int = 1,
) -> BandStructure:
    """The lowest ``bands`` Bloch frequencies of a periodic cell (a
    :class:`~morphogen.mesh.tetra.TetMesh`, or a :class:`~morphogen.image.VoxelImage`
    cut into six tetrahedra per voxel, keeping ``phases``) along ``path`` (corners of the
    Brillouin zone, ``points`` per segment; or an array of wave vectors; by default
    Γ–X–M–Γ–R, Γ–X–M–Γ in the plane of an image one voxel thick), with elements of
    ``order`` 1 or 2. The materials need a ``density``; void phases are left out, as the
    clusters of elements that touch no face of the box. ``waves``: ``"elastic"`` (the
    vector waves of the solid); ``"plane"``, those of them polarized in the plane of a cell
    invariant along z (plane strain); the scalar waves of :data:`SCALAR_WAVES` (``"acoustic"``,
    and ``"shear"``, ``"tm"``, ``"te"`` in the plane of a cell invariant along z) with
    the coefficients of the materials (:func:`wave_coefficients`,
    :func:`scalar_band_structure`); or ``"electromagnetic"``, the vector waves of light in
    a voxel image of any morphology, by plane waves on its voxels or on a grid
    ``coarsen`` times coarser (:func:`~morphogen.homogenization.photonic.
    electromagnetic_band_structure`; ``order`` and ``phases`` do not apply)."""
    if waves not in WAVES:
        raise ValueError(f"waves: one of {WAVES}, got {waves!r}")
    path = _default_path(sample, path)
    if waves == "electromagnetic":
        from morphogen.homogenization.photonic import electromagnetic_band_structure

        eps, mu = electromagnetic_coefficients(materials)
        return electromagnetic_band_structure(
            sample, eps, path, permeability=mu, bands=bands, points=points, coarsen=coarsen
        )
    if waves in PLANE_WAVES or waves == "plane":
        _check_plane(sample, path, points, waves)
    if waves in SCALAR_WAVES:
        a, b = wave_coefficients(waves, materials)
        return scalar_band_structure(
            sample, a, b, path, bands=bands, points=points, order=order, phases=phases
        )
    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if int(order) == 2:
        mesh = mesh.quadratic().straight()  # the mass matrices are those of straight edges
    elif int(order) == 1:
        mesh = mesh.linear()
    else:
        raise ValueError("order: 1 or 2")
    problem = FEElasticProblem(mesh, materials, bc="periodic")
    if problem.empty:
        raise ValueError("band_structure: no material in the cell")
    mesh = problem.mesh
    missing = sorted({int(p) for p in mesh.phase if materials[int(p)].density is None})
    if missing:
        raise ValueError(f"band_structure: give the density of phase(s) {missing}")
    density = np.array([materials[int(p)].density for p in mesh.phase], dtype=float)
    stiffness = _displacements(problem._stiffness().tocsr(), waves)
    nd = len(DISPLACEMENTS[waves])
    mass = sp.kron(mass_matrix(mesh, density), sp.identity(nd), format="csr")
    ks, dist, labels = _path(mesh, path, points)
    freqs = _bands(stiffness, mass, mesh, nd, ks, bands)
    return BandStructure(ks, dist, freqs, labels)


def plate_band_structure(
    sample,
    materials: dict[int, Material],
    path=None,
    *,
    bands: int = 12,
    points: int = 12,
    order: int = 2,
    phases=None,
    resultants=None,
    temperature: float | None = None,
    content: float | None = None,
    held=None,
) -> BandStructure:
    """The lowest ``bands`` Bloch frequencies of a plate periodic in its plane, its faces
    free: the guided waves of phononic plates (holes, inclusions, pillars), of laminates
    and of sandwich panels; prestressed by membrane ``resultants`` (N11, N22, N12, and M11,
    M22, M12 if given) and the changes of ``temperature`` and of ``content``, its
    generalized strains ``held`` at zero (as for
    :func:`~morphogen.homogenization.plate_buckling.plate_buckling`), the geometric stiffness
    of the prestress added to its own: compressed, its flexural waves soften, to vanish at
    the load factors of its buckling (those of straight elements). ``sample``: the cell of
    the plate through its whole thickness, normal to ``z`` (a
    :class:`~morphogen.mesh.tetra.TetMesh` of its box, such as those of
    :func:`~morphogen.homogenization.plates.plate_cell`, or a
    :class:`~morphogen.image.VoxelImage` cut into six tetrahedra per voxel, keeping
    ``phases``), periodic along ``x`` and ``y`` only (the periodic map of a plate). ``path``:
    corners of the Brillouin zone of its plane (Γ–X–M–Γ by default, ``("G", "X", "M", "Y",
    "G")`` for a rectangular cell, ``points`` wave vectors per segment) or an array of wave
    vectors, all in the plane. Elements of ``order`` 1 or 2; 10-node elements may be
    curved (the interfaces of :func:`~morphogen.mesh.triangles.disc_mesh`), their mass then
    integrated exactly. The materials need a ``density``; void phases are left out, as for
    the stiffness of the plate. The frequencies are in the units of the materials and of
    the cell: ``ω² = stress / (density × length²)``."""
    from morphogen.homogenization.plates import PlateProblem

    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if not isinstance(mesh, TetMesh):
        raise TypeError("plate_band_structure: the cell of a plate (a TetMesh or a VoxelImage)")
    if int(order) == 2:
        mesh = mesh.quadratic()
    elif int(order) == 1:
        mesh = mesh.linear()
    else:
        raise ValueError("order: 1 or 2")
    problem = PlateProblem(mesh, materials)
    if problem.empty:
        raise ValueError("plate_band_structure: no material in the cell")
    mesh = problem.mesh
    missing = sorted({int(p) for p in mesh.phase if materials[int(p)].density is None})
    if missing:
        raise ValueError(f"plate_band_structure: give the density of phase(s) {missing}")
    ks, dist, labels = _path(mesh, PLATE_PATH if path is None else path, points)
    if np.any(np.abs(ks[:, 2]) > 1e-12 * max(float(np.abs(ks).max()), 1e-300)):
        raise ValueError("plate_band_structure: the waves of a plate run along its plane, wave "
                         "vectors of no component along z (a path such as G X M G)")  # fmt: skip
    density = np.array([materials[int(p)].density for p in mesh.phase], dtype=float)
    stiffness = problem._stiffness().tocsr()
    from morphogen.homogenization.plate_buckling import _cell_prestress, _prestress_loading

    loading = _prestress_loading(resultants, temperature, content, held)
    if loading is not None:
        stiffness = stiffness + _cell_prestress(problem, materials, *loading)[0]
    mass = sp.kron(mass_matrix(mesh, density), sp.identity(3), format="csr")
    freqs = _bands(stiffness, mass, mesh, 3, ks, bands, axes=(0, 1))
    return BandStructure(ks, dist, freqs, labels)


#: the operators of the strains (Voigt 11 22 33 23 13 12, engineering shears) of the
#: derivatives of a displacement along x, y and z
_STRAINS = np.zeros((3, 6, 3))
_STRAINS[0, 0, 0] = _STRAINS[0, 4, 2] = _STRAINS[0, 5, 1] = 1.0
_STRAINS[1, 1, 1] = _STRAINS[1, 3, 2] = _STRAINS[1, 5, 0] = 1.0
_STRAINS[2, 2, 2] = _STRAINS[2, 3, 1] = _STRAINS[2, 4, 0] = 1.0


def _lagrange(degree: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Lagrange shapes of a degree on ``[-1, 1]`` (equally spaced nodes) and their
    derivatives at the points ``x`` (points x shapes)."""
    nodes = np.linspace(-1.0, 1.0, degree + 1)
    values = np.ones((len(x), degree + 1))
    slopes = np.zeros((len(x), degree + 1))
    for a in range(degree + 1):
        others = [b for b in range(degree + 1) if b != a]
        for b in others:
            values[:, a] *= (x - nodes[b]) / (nodes[a] - nodes[b])
        for c in others:
            term = np.full(len(x), 1.0 / (nodes[a] - nodes[c]))
            for b in others:
                if b != c:
                    term *= (x - nodes[b]) / (nodes[a] - nodes[b])
            slopes[:, a] += term
    return values, slopes


def _layer_stiffness(layer, density: bool = True) -> tuple[float, np.ndarray, float]:
    """The thickness, the stiffness (6 x 6, in the axes of the plate) and the density of a
    layer ``(thickness, material)`` or ``(thickness, material, orientation)`` (0 when
    ``density`` is not needed and not given)."""
    if len(layer) not in (2, 3):
        raise ValueError("laminate: layers (thickness, material) or (thickness, material, "
                         "orientation)")  # fmt: skip
    thickness, material = float(layer[0]), layer[1]
    if not thickness > 0:
        raise ValueError("laminate: the thicknesses of the layers must be positive")
    if not isinstance(material, Material) or material.void or not material.elastic:
        raise ValueError("laminate: each layer of an elastic material")
    if density and material.density is None:
        raise ValueError("laminate_waves: each layer of an elastic material with a density")
    euler = None
    if len(layer) == 3 and layer[2] is not None:
        euler = np.atleast_1d(np.asarray(layer[2], dtype=float))
        euler = np.array([euler[0], 0.0, 0.0]) if euler.size == 1 else euler
        if euler.size != 3:
            raise ValueError("laminate: an orientation is an angle about z or three Bunge "
                             "angles")  # fmt: skip
    return (
        thickness,
        np.asarray(material.matrix("elastic", euler), dtype=float),
        float(material.density or 0.0),
    )


def _laminate_matrices(layers, elements: int, degree: int,
                       density: bool = True) -> tuple[dict, np.ndarray]:  # fmt: skip
    """The parts of the stiffness of the waves of a laminate across its thickness (the
    terms of ``k1²``, ``k1 k2``, ``k2²``, of ``i k1`` and ``i k2`` and of none) and its mass
    (zero without the densities, when not ``density``)."""
    x, w = roots_legendre(degree + 2)
    values, slopes = _lagrange(degree, x)
    parsed = [_layer_stiffness(layer, density) for layer in layers]
    if not parsed:
        raise ValueError("laminate_waves: one layer at least")
    size = 3 * (len(parsed) * elements * degree + 1)
    parts = {key: np.zeros((size, size)) for key in ("11", "12", "22", "31", "32", "33")}
    mass = np.zeros((size, size))
    d1, d2, d3 = _STRAINS
    first = 0
    for thickness, c, rho in parsed:
        jac = 0.5 * thickness / elements
        nn = (values.T * w) @ values * jac  # int N_a N_b
        nd = (values.T * w) @ slopes  # int N_a N_b' (the Jacobian cancels)
        dd = (slopes.T * w) @ slopes / jac  # int N_a' N_b'
        blocks = {"11": np.kron(nn, d1.T @ c @ d1), "12": np.kron(nn, d1.T @ c @ d2),
                  "22": np.kron(nn, d2.T @ c @ d2), "31": np.kron(nd.T, d3.T @ c @ d1),
                  "32": np.kron(nd.T, d3.T @ c @ d2), "33": np.kron(dd, d3.T @ c @ d3)}  # fmt: skip
        block_mass = np.kron(nn, rho * np.eye(3))
        for _ in range(elements):
            dofs = slice(3 * first, 3 * (first + degree + 1))
            for key, block in blocks.items():
                parts[key][dofs, dofs] += block
            mass[dofs, dofs] += block_mass
            first += degree
    return parts, mass


def _folded(frequencies_at, wavevectors, periods, count: int) -> np.ndarray:
    """The lowest ``count`` frequencies at each wave vector of the waves of a plate
    invariant in its plane, folded into the Brillouin zone of a cell of ``periods``: those
    at ``k + G`` for its reciprocal vectors ``G``, ring by ring of ``G`` until two rings
    bring nothing below the ``count``-th found (the lowest wave rises with ``|k + G|``)."""
    edges = np.asarray(periods, dtype=float).reshape(-1)
    if edges.size != 2 or not np.all(np.isfinite(edges)) or np.any(edges <= 0):
        raise ValueError("periods: the two edges of the cell along x and y, positive")
    g = 2.0 * np.pi / edges
    out = np.zeros((len(wavevectors), count))
    for i, k in enumerate(np.asarray(wavevectors, dtype=float)):
        found = np.sort(frequencies_at(k[:2]))[:count]
        ring, quiet = 1, 0
        while quiet < 2:
            shifts = [(a, b) for a in range(-ring, ring + 1) for b in range(-ring, ring + 1)
                      if max(abs(a), abs(b)) == ring]  # fmt: skip
            values = [np.sort(frequencies_at(k[:2] + g * (a, b)))[:count] for a, b in shifts]
            found = np.sort(np.concatenate([found, *values]))[:count]
            full = found.size == count
            quiet = quiet + 1 if full and min(v[0] for v in values) > found[-1] else 0
            ring += 1
            if ring > 200:
                raise RuntimeError("the folded waves: no lowest frequencies within 200 rings")
        out[i] = found
    return out


@without_blas_threads  # (small dense problems, many of them: 60 times faster)
def laminate_waves(
    layers,
    wavevectors,
    *,
    modes: int = 12,
    periods=None,
    elements: int = 8,
    degree: int = 4,
    resultants=None,
    temperature: float | None = None,
    content: float | None = None,
    held=None,
) -> np.ndarray:
    """The angular frequencies of the guided waves of a laminate, a plate of homogeneous
    layers its faces free (the Lamb waves and the shear horizontal waves of a homogeneous
    plate), at wave vectors of its plane (n x 2 or n x 3): the lowest ``modes`` at each
    (wave vectors x modes, increasing); prestressed by membrane ``resultants`` and the
    changes of ``temperature`` and of ``content``, its strains ``held`` (as for
    :func:`~morphogen.homogenization.plate_buckling.laminate_buckling`), the geometric
    stiffness of the prestress of each layer added to the stiffness (zero frequencies where
    it buckles, the unstable ones clipped to zero). ``layers``: from the lower face, ``(thickness,
    material)`` or ``(thickness, material, orientation)``, the orientation that of a ply of
    :func:`~morphogen.homogenization.plates.plate_cell` (an angle about ``z`` in degrees, or
    three Bunge angles); the materials need a density. By semi-analytical finite elements
    across the thickness: ``u = U(z) exp(i k.x)``, ``elements`` Lagrange elements of
    ``degree`` per layer, the Hermitian problem ``K(k) U = ω² M U`` (Rayleigh and Lamb's
    relations of a homogeneous plate to 1e-7 with the defaults). ``periods``: the edges
    ``(Lx, Ly)`` of a cell of the plate, the waves folded into its Brillouin zone (those at
    ``k + G`` for the reciprocal vectors ``G``): the bands of :func:`plate_band_structure`
    of a cell of the laminate. In the units of the materials and of the thicknesses."""
    if int(elements) < 1 or int(degree) < 1:
        raise ValueError("laminate_waves: one element of degree 1 at least per layer")
    from morphogen.homogenization.plate_buckling import (
        _laminate_geometric,
        _laminate_prestress,
        _prestress_loading,
    )

    parts, mass = _laminate_matrices(layers, int(elements), int(degree))
    count = int(modes)
    if not 0 < count <= mass.shape[0]:
        raise ValueError(f"laminate_waves: between 1 and {mass.shape[0]} modes, got {modes}")
    loading = _prestress_loading(resultants, temperature, content, held)
    stresses = None
    if loading is not None:
        stresses, _ = _laminate_prestress(layers, *loading, int(elements), int(degree))

    def at(k):
        k1, k2 = float(k[0]), float(k[1])
        cross = k1 * parts["31"] + k2 * parts["32"]
        stiff = (k1 * k1 * parts["11"] + k1 * k2 * (parts["12"] + parts["12"].T)
                 + k2 * k2 * parts["22"] + parts["33"] + 1j * (cross - cross.T))  # fmt: skip
        if stresses is not None:
            stiff = stiff + _laminate_geometric(stresses, k1, k2)
        values = eigh(0.5 * (stiff + stiff.conj().T), mass, eigvals_only=True,
                      subset_by_index=(0, count - 1))  # fmt: skip
        return np.sqrt(np.clip(values, 0.0, None))

    ks = np.atleast_2d(np.asarray(wavevectors, dtype=float))
    if ks.shape[1] not in (2, 3) or (ks.shape[1] == 3 and np.any(ks[:, 2] != 0.0)):
        raise ValueError("laminate_waves: wave vectors of the plane (n x 2, or n x 3 with no "
                         "component along z)")  # fmt: skip
    if periods is not None:
        return _folded(at, ks, periods, count)
    return np.array([at(k) for k in ks])


def _start(size: int) -> np.ndarray:
    """The starting vector of the Arnoldi iterations of a Hermitian problem of ``size``
    unknowns: the same on every run and every platform (ARPACK's own is random)."""
    return np.random.default_rng(0).standard_normal(2 * size).view(complex)


def _hermitian(h: sp.spmatrix) -> sp.spmatrix:
    """The Hermitian part ``(H + H^H) / 2`` of a Bloch matrix ``T^H A T``, Hermitian to
    its rounding."""
    return 0.5 * (h + h.getH())
