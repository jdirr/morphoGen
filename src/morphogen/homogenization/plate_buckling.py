"""The local buckling of periodic plates: the wrinkling and the dimpling of the faces of
sandwich panels, the buckling of the walls of their cores, from the cell of the plate.

Membrane resultants ``N`` (and moments ``M``) load the cell of a plate
(:mod:`~morphogen.homogenization.plates`):
its periodic linear solution, the displacements of the generalized strains
``[[A, B], [B^T, D]]^-1 (N, M)``, is the prestress ``σ⁰`` of its linear buckling, whose
geometric (initial-stress) stiffness is ``δ_ij ∫ ∇N_a · σ⁰ ∇N_b dV``
(:func:`~morphogen.homogenization.bifurcation.initial_stress_matrix`). The modes of an
infinite plate are Bloch waves along its plane, ``u(x + n∘L) = u(x) exp(i k·(n∘L))``, its
faces free (the periodic map of the plate, as for its Bloch waves,
:func:`~morphogen.homogenization.bloch.plate_band_structure`): at each wave vector the
load factors ``λ`` of ``(K + λ K_G) φ = 0`` are the inverses of the largest eigenvalues of
``-K_G φ = μ K φ`` (:func:`plate_buckling`). The modes of long wavelengths are the global
buckling of the plate, whose load falls to zero with ``k`` (an infinite plate buckles under
any compression); those of the corners of the zone and the minima of the bands at finite
wave vectors are its local modes: the faces dimpling over the cells of a honeycomb, the
walls of a core, the wrinkling of faces on a soft core at the wavelength that their
bending and the core's stiffness set.

A laminate of homogeneous layers has its buckling in closed form along its thickness
(:func:`laminate_buckling`: semi-analytical finite elements across it, the prestress of
each layer that of the classical theory of laminates), and the homogenized plate its
global buckling (:func:`homogenized_buckling`: the deflection of a wave alone loaded by
the membrane forces, its bending and its transverse shear in series — Allen's sandwich,
whose shear crimping bounds the load at short wavelengths).

References: G. Geymonat, S. Müller, N. Triantafyllidis, Arch. Ration. Mech. Anal. 122
(1993) 231; H. G. Allen, Analysis and Design of Structural Sandwich Panels (1969);
S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability (1961).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from morphogen.homogenization.bloch import (
    PLATE_PATH,
    _bloch_map,
    _bloch_operator,
    _lagrange,
    _laminate_matrices,
    _layer_stiffness,
    _path,
    _real,
    voxel_tet_mesh,
)
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh
from morphogen.settings import without_blas_threads

__all__ = [
    "PlateBuckling",
    "buckling_entries",
    "buckling_entry_names",
    "homogenized_buckling",
    "laminate_buckling",
    "plate_buckling",
]


@dataclass
class PlateBuckling:
    """The load factors (``factors``: wave vectors x modes, increasing) of the linear
    buckling of a periodic plate under ``resultants`` (N11, N22, N12, M11, M22, M12) times
    them, at the ``wavevectors`` of its plane, their ``distance`` along the path and the
    positions and names of its corners (``labels``)."""

    wavevectors: np.ndarray
    distance: np.ndarray
    factors: np.ndarray
    labels: list
    resultants: np.ndarray

    def corners(self) -> dict[str, np.ndarray]:
        """The load factors at the corners of the path, by name (Γ, X, M...): the local modes
        that repeat over one cell or over two along an axis."""
        rows = [int(np.argmin(np.abs(self.distance - d))) for d, _ in self.labels]
        return {name: self.factors[row] for (_, name), row in zip(self.labels, rows, strict=True)}

    def minima(self) -> list[tuple[float, np.ndarray]]:
        """The local modes along the path: the local minima of its lowest band, wave vectors
        where it is lower than at both neighbours (an end of the path than at its one
        neighbour), increasing, ``(factor, wave vector)``; the global branch left out — the
        points next to Γ along which the lowest band rises from zero, away from Γ."""
        low = self.factors[:, 0]
        n = len(low)
        gamma = {i for i, k in enumerate(self.wavevectors) if np.allclose(k[:2], 0.0)}
        globals_ = set()
        for g in gamma:
            for step in (1, -1):
                i = g + step
                while 0 <= i < n and i not in gamma:
                    globals_.add(i)
                    after = i + step
                    if not 0 <= after < n or after in gamma or not low[after] >= low[i]:
                        break
                    i = after
        out = []
        for i, value in enumerate(low):
            if i in globals_ or not np.isfinite(value):
                continue
            neighbours = [low[j] for j in (i - 1, i + 1) if 0 <= j < n and j not in globals_]
            seen = any(np.allclose(k, self.wavevectors[i]) for _, k in out)
            if not seen and all(value <= other for other in neighbours if np.isfinite(other)):
                out.append((float(value), self.wavevectors[i].copy()))  # (Γ at both ends: once)
        return sorted(out, key=lambda item: item[0])

    def plot(self, ax=None, *, scale: float = 1.0, ylabel: str = "load factor"):
        """Draw the load factors (times ``scale``) along the path with its corners
        (matplotlib, without pyplot); returns the axes."""
        if ax is None:
            from morphogen.viz.figures import _figure

            ax = _figure(5.0, 4.0).subplots()
        for position, _ in self.labels:
            ax.axvline(position, color="0.6", lw=0.6)
        ax.plot(self.distance, self.factors * scale, color="C0", lw=1.2)
        if self.labels:
            ax.set_xticks([d for d, _ in self.labels], [n for _, n in self.labels])
        ax.set_xlim(self.distance[0], self.distance[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_ylabel(ylabel)
        return ax


def buckling_entry_names(path=PLATE_PATH) -> tuple[str, ...]:
    """The names of the scalar entries of the local buckling of a plate along ``path``
    (:func:`buckling_entries`): the lowest load factor at each corner of the path, once
    each (``G`` for Γ), and ``local``, the lowest local minimum of its lowest band."""
    names = []
    for corner in path:
        if isinstance(corner, str) and corner not in names:
            names.append(corner)
    return (*names, "local")


def buckling_entries(result: dict) -> dict[str, float]:
    """The scalar entries of the local buckling of a plate (the result of the property
    ``plate_buckling`` of :func:`~morphogen.homogenization.apparent.homogenize`): the lowest
    load factor at each corner of its path and the lowest local minimum (NaN without one)."""
    out = {("G" if name == "Γ" else name): float(row[0]) for name, row in result["corners"].items()}
    out["local"] = float(result["local"])
    return out


def _resultants(resultants) -> np.ndarray:
    """The six generalized stresses (N11, N22, N12, M11, M22, M12) of 3 or 6 values."""
    values = np.asarray(resultants, dtype=float).reshape(-1)
    if values.size not in (3, 6) or not np.all(np.isfinite(values)):
        raise ValueError("resultants: N11, N22, N12 (and M11, M22, M12), finite")
    out = np.zeros(6)
    out[: values.size] = values
    if not np.any(out[:3]):
        raise ValueError("resultants: membrane forces that load the plate (N11, N22, N12)")
    return out


def _factors(stiffness, geometric, mesh: TetMesh, ks, modes: int) -> np.ndarray:
    """The lowest ``modes`` load factors of ``(K + λ K_G) φ = 0`` for the Bloch modes of a
    plate cell (periodic along x and y) at each wave vector: the inverses of the largest
    positive eigenvalues of ``-K_G φ = μ K φ`` (Lanczos with the factorization of ``K``), the
    translations held at Γ and its images; NaN where fewer modes buckle."""
    t, periods = _bloch_map(mesh, (0, 1))
    size = np.asarray(mesh.size, dtype=float)
    out = np.full((len(ks), modes), np.nan)
    for i, k in enumerate(ks):
        tn = _bloch_operator(t, periods, k, 3)
        kr = _real(tn.getH() @ stiffness @ tn)
        gr = _real(tn.getH() @ geometric @ tn)
        n = kr.shape[0] // 2
        frac = np.asarray(k[:2], dtype=float) * size[:2] / (2.0 * np.pi)
        if np.allclose(frac, np.round(frac), atol=1e-9):  # the translations: a node held
            keep = np.ones(2 * n, dtype=bool)
            keep[[0, 1, 2, n, n + 1, n + 2]] = False
            index = np.flatnonzero(keep)
            kr, gr = kr[index][:, index], gr[index][:, index]
        lu = splu(kr.tocsc(), permc_spec="MMD_AT_PLUS_A")
        inverse = LinearOperator(kr.shape, matvec=lu.solve, dtype=float)
        count = min(2 * modes, kr.shape[0] - 1)
        mu = eigsh(-gr, count, M=kr, Minv=inverse, which="LA", return_eigenvectors=False)
        mu = np.sort(mu)[::-1]
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        lam = 1.0 / mu[mu > floor][0::2]  # (each twice in the real form)
        out[i, : min(modes, lam.size)] = lam[:modes]
    return out


def plate_buckling(
    sample,
    materials: dict[int, Material],
    resultants,
    path=None,
    *,
    modes: int = 4,
    points: int = 12,
    order: int = 2,
    phases=None,
) -> PlateBuckling:
    """The linear buckling of a plate periodic in its plane under ``λ`` times the membrane
    ``resultants`` (N11, N22, N12, and M11, M22, M12 if given: forces and moments per unit
    length, negative in compression), for the Bloch modes of the wave vectors of ``path``
    (corners of the zone of its plane, Γ–X–M–Γ by default, ``points`` per segment; or an
    array of wave vectors in its plane): the lowest ``modes`` load factors at each. The
    ``sample`` is the cell of the plate through its whole thickness, normal to ``z`` (a
    :class:`~morphogen.mesh.tetra.TetMesh` of its box, such as those of
    :func:`~morphogen.homogenization.plates.plate_cell`, or a voxel image cut into six
    tetrahedra per voxel, keeping ``phases``), its elements of ``order`` 1 or 2 (the
    geometric stiffness of straight elements). Void phases are left out. The prestress is
    the periodic linear solution of the cell under the resultants, the faces free; the
    buckling of long waves is the global buckling of the plate (its load falls to zero at
    Γ), its local modes the minima of the bands (:meth:`PlateBuckling.minima`) and the
    corners of the zone (:meth:`PlateBuckling.corners`)."""
    from morphogen.homogenization.bifurcation import initial_stress_matrix
    from morphogen.homogenization.plates import PlateProblem

    loads = _resultants(resultants)
    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if not isinstance(mesh, TetMesh):
        raise TypeError("plate_buckling: the cell of a plate (a TetMesh or a VoxelImage)")
    if int(order) == 2:
        mesh = mesh.quadratic()
    elif int(order) == 1:
        mesh = mesh.linear()
    else:
        raise ValueError("order: 1 or 2")
    if int(modes) < 1:
        raise ValueError("plate_buckling: one mode at least")
    problem = PlateProblem(mesh, materials)
    if problem.empty:
        raise ValueError("plate_buckling: no material in the cell")
    cell = problem.mesh
    ks, dist, labels = _path(cell, PLATE_PATH if path is None else path, points)
    if np.any(np.abs(ks[:, 2]) > 1e-12 * max(float(np.abs(ks).max()), 1e-300)):
        raise ValueError("plate_buckling: the modes of a plate run along its plane, wave "
                         "vectors of no component along z (a path such as G X M G)")  # fmt: skip
    strains = np.linalg.solve(problem.stiffness(), loads)
    prestress = problem.unit_displacements() @ strains
    geometric = initial_stress_matrix(problem, prestress).tocsr()
    factors = _factors(problem._stiffness().tocsr(), geometric, cell, ks, int(modes))
    return PlateBuckling(ks, dist, factors, labels, loads)


def _laminate_geometry(layers, elements: int, degree: int):
    """For each layer of a laminate: its reduced stiffness (plane stress, 3 x 3), the
    integrals of the products of the shapes over it and those times ``z`` (from the middle
    of the laminate), on the nodes of :func:`~morphogen.homogenization.bloch.
    _laminate_matrices`; and the laminate's stiffness ``[[A, B], [B^T, D]]``."""
    from numpy.polynomial.legendre import leggauss

    x, w = leggauss(degree + 2)
    values, _ = _lagrange(degree, x)
    parsed = [_layer_stiffness(layer, density=False) for layer in layers]
    nodes = len(parsed) * elements * degree + 1
    h = sum(t for t, _, _ in parsed)
    plane, normal = [0, 1, 5], [2, 3, 4]
    abd = np.zeros((6, 6))
    out, first, z0 = [], 0, -0.5 * h
    for thickness, c, _ in parsed:
        q = c[np.ix_(plane, plane)] - c[np.ix_(plane, normal)] @ np.linalg.solve(
            c[np.ix_(normal, normal)], c[np.ix_(normal, plane)]
        )
        z1 = z0 + thickness
        abd[:3, :3] += q * (z1 - z0)
        abd[:3, 3:] += q * (z1**2 - z0**2) / 2.0
        abd[3:, 3:] += q * (z1**3 - z0**3) / 3.0
        jac = 0.5 * thickness / elements
        nn = np.zeros((nodes, nodes))
        znn = np.zeros((nodes, nodes))
        for e in range(elements):
            z = z0 + jac * (2 * e + 1.0 + x)  # the points of the element
            span = slice(first, first + degree + 1)
            nn[span, span] += (values.T * w) @ values * jac
            znn[span, span] += (values.T * (w * z)) @ values * jac
            first += degree
        out.append((q, nn, znn))
        z0 = z1
    abd[3:, :3] = abd[:3, 3:].T
    return out, abd


@without_blas_threads  # (small dense problems, many of them)
def laminate_buckling(
    layers,
    resultants,
    wavevectors,
    *,
    modes: int = 4,
    elements: int = 8,
    degree: int = 4,
) -> np.ndarray:
    """The lowest ``modes`` load factors of the linear buckling of a laminate (``layers``
    as for :func:`~morphogen.homogenization.bloch.laminate_waves`: from the lower face,
    ``(thickness, material)`` or ``(thickness, material, orientation)``) under ``λ`` times
    the membrane ``resultants`` (N11, N22, N12, and M11, M22, M12 if given) at wave vectors
    of its plane (n x 2 or n x 3): its modes ``u = U(z) exp(i k.x)`` by semi-analytical
    finite elements across its thickness, the prestress of each layer that of the classical
    theory of laminates (``Q (e + z kappa)``, the generalized strains of the resultants), its
    geometric stiffness ``∫ (k.σ⁰.k) N N dz``. Infinite where nothing buckles (in tension,
    at ``k = 0``). The minimum over the wave vectors of a sandwich of a soft core is the
    wrinkling of its faces."""
    loads = _resultants(resultants)
    if int(elements) < 1 or int(degree) < 1:
        raise ValueError("laminate_buckling: one element of degree 1 at least per layer")
    parts, _ = _laminate_matrices(layers, int(elements), int(degree), density=False)
    geometry, abd = _laminate_geometry(layers, int(elements), int(degree))
    strains = np.linalg.solve(abd, loads)
    stresses = [(q @ strains[:3], q @ strains[3:], nn, znn) for q, nn, znn in geometry]
    count = int(modes)
    if count < 1:
        raise ValueError("laminate_buckling: one mode at least")
    ks = np.atleast_2d(np.asarray(wavevectors, dtype=float))
    if ks.shape[1] not in (2, 3) or (ks.shape[1] == 3 and np.any(ks[:, 2] != 0.0)):
        raise ValueError("laminate_buckling: wave vectors of the plane (n x 2, or n x 3 with no "
                         "component along z)")  # fmt: skip
    out = np.full((len(ks), count), np.inf)
    for i, k in enumerate(ks):
        k1, k2 = float(k[0]), float(k[1])
        if k1 == 0.0 and k2 == 0.0:
            continue
        cross = k1 * parts["31"] + k2 * parts["32"]
        stiff = (k1 * k1 * parts["11"] + k1 * k2 * (parts["12"] + parts["12"].T)
                 + k2 * k2 * parts["22"] + parts["33"] + 1j * (cross - cross.T))  # fmt: skip
        geometric = np.zeros(parts["33"].shape[0] // 3 * np.array([1, 1]))
        for s0, s1, nn, znn in stresses:
            f0 = k1 * k1 * s0[0] + k2 * k2 * s0[1] + 2.0 * k1 * k2 * s0[2]
            f1 = k1 * k1 * s1[0] + k2 * k2 * s1[1] + 2.0 * k1 * k2 * s1[2]
            geometric += f0 * nn + f1 * znn
        mu = eigh(-np.kron(geometric, np.eye(3)), 0.5 * (stiff + stiff.conj().T),
                  eigvals_only=True)  # fmt: skip
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        lam = np.sort(1.0 / mu[mu > floor])
        out[i, : min(count, lam.size)] = lam[:count]
    return out


@without_blas_threads  # (small dense problems, many of them)
def homogenized_buckling(stiffness: dict, resultants, wavevectors, *,
                         shear: bool = True) -> np.ndarray:  # fmt: skip
    """The load factors of the global buckling of the homogenized plate (``stiffness``: the
    result of :func:`~morphogen.homogenization.plates.plate_stiffness`, with its transverse
    shear for ``shear``) under ``λ`` times the membrane ``resultants`` (N11, N22, N12) at
    wave vectors of its plane: the membrane forces load the deflection ``W`` of a wave
    alone, ``λ(k) = 1 / ((-N:k⊗k) [K(k)^-1]_WW)`` with ``K(k)`` the stiffness of the plane
    wave of :func:`~morphogen.homogenization.plates.plate_waves` — Kirchhoff and Love's
    ``D(k) k^2 / (-N:k⊗k / k^2)``, and with the shear of Reissner and Mindlin the bending
    and the shear in series, whose shear crimping ``F`` bounds the load as ``k`` grows
    (Allen's sandwich). Infinite in tension and at ``k = 0``: one factor per wave vector."""
    from morphogen.homogenization.plates import _wave_operator

    loads = _resultants(resultants)
    if np.any(loads[3:]):
        raise ValueError("homogenized_buckling: membrane forces only (N11, N22, N12)")
    use_shear = bool(shear) and stiffness.get("shear_stiffness") is not None
    abd = np.asarray(stiffness["tensor"], dtype=float)
    c = abd
    if use_shear:
        c = np.zeros((8, 8))
        c[:6, :6] = abd
        c[6:, 6:] = np.asarray(stiffness["shear_stiffness"], dtype=float)
    n11, n22, n12 = loads[:3]

    def at(k):
        k1, k2 = float(k[0]), float(k[1])
        load = -(n11 * k1 * k1 + n22 * k2 * k2 + 2.0 * n12 * k1 * k2)
        if load <= 0.0:
            return np.array([np.inf])
        g = _wave_operator(k, use_shear)
        matrix = g.conj().T @ c @ g
        compliance = np.linalg.inv(0.5 * (matrix + matrix.conj().T))
        return np.array([1.0 / (load * float(compliance[2, 2].real))])

    ks = np.atleast_2d(np.asarray(wavevectors, dtype=float))
    if ks.shape[1] not in (2, 3) or (ks.shape[1] == 3 and np.any(ks[:, 2] != 0.0)):
        raise ValueError("homogenized_buckling: wave vectors of the plane (n x 2, or n x 3 with "
                         "no component along z)")  # fmt: skip
    return np.array([at(k)[0] for k in ks])
