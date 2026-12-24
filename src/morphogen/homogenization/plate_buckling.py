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

A change of temperature ``ΔT`` (or of the content ``Δc`` of an absorbed species) loads
the plate through the eigenstrains of its phases, ``α ΔT`` (``β Δc``, their swelling):
held in its plane (``held="plane"``: its membrane strains zero, as between edges that do
not move; ``"flat"``: its curvatures zero too; or the components named by their
resultants), the plate takes the resultants ``Σ = K e + R ΔT`` of its generalized strains
``e`` (zero on the held components, the resultants given on the others) and of its
eigenstrains held flat (``R``: those of
:meth:`~morphogen.homogenization.plates.PlateProblem.thermal_resultants`), and its cell
the stress ``σ⁰ = D (ε(u) - ε*)`` — with the stresses that the mismatch of the expansions
of its phases leaves within it, free or held. The load factors multiply the whole
loading: under ``ΔT`` alone they are the critical changes of temperature over ``ΔT``.

References: G. Geymonat, S. Müller, N. Triantafyllidis, Arch. Ration. Mech. Anal. 122
(1993) 231; H. G. Allen, Analysis and Design of Structural Sandwich Panels (1969);
S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability (1961); E. A. Thornton, Appl.
Mech. Rev. 46 (1993) 485 (thermal buckling of plates and shells).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigs

from morphogen._sparse import spd_lu
from morphogen.homogenization.bloch import (
    PLATE_PATH,
    _bloch_map,
    _bloch_operator,
    _factor_bytes,
    _hermitian,
    _lagrange,
    _laminate_matrices,
    _layer_stiffness,
    _over_wavevectors,
    _path,
    _start,
    voxel_tet_mesh,
)
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh
from morphogen.settings import without_blas_threads

__all__ = [
    "HELD",
    "SMALL_STRAIN",
    "PlateBuckling",
    "buckling_entries",
    "buckling_entry_names",
    "homogenized_buckling",
    "laminate_buckling",
    "plate_buckling",
]


#: The generalized strains of a plate held at zero, by name: ``"plane"`` its membrane
#: strains (the plate restrained in its plane), ``"flat"`` all six (its curvatures too);
#: otherwise the components named by their resultants (``("N11",)``: held along x alone)
HELD = {"plane": ("N11", "N22", "N12"), "flat": ("N11", "N22", "N12", "M11", "M22", "M12")}
#: The largest elastic strain of the cell under its loading times a load factor beyond
#: which the factor is out of the small strains of the linear buckling
#: (:meth:`PlateBuckling.small`): the surface modes of a free bimetal, at strains of order
#: one, bound nothing physical
SMALL_STRAIN = 0.1

log = logging.getLogger(__name__)

_NAMES = HELD["flat"]


@dataclass
class PlateBuckling:
    """The load factors (``factors``: wave vectors x modes, increasing) of the linear
    buckling of a periodic plate under its loading times them — the ``resultants`` (N11,
    N22, N12, M11, M22, M12; those of its held strains their reactions) and the generalized
    ``strains`` that it takes, under the changes of ``temperature`` and of ``content`` too
    —, at the ``wavevectors`` of its plane, their ``distance`` along the path and the
    positions and names of its corners (``labels``); ``strain``, the largest elastic strain
    of the cell under its loading (per unit load factor: a factor ``λ`` strains it by ``λ
    strain``)."""

    wavevectors: np.ndarray
    distance: np.ndarray
    factors: np.ndarray
    labels: list
    resultants: np.ndarray
    strains: np.ndarray | None = None
    temperature: float = 0.0
    content: float = 0.0
    strain: float = float("nan")

    def small(self, limit: float = SMALL_STRAIN) -> np.ndarray:
        """Whether each load factor leaves the cell within the small strains of the linear
        buckling (as :attr:`factors`): its largest elastic strain under the factor, ``λ
        strain``, at most ``limit``; true where the strain is unknown."""
        if not np.isfinite(self.strain):
            return np.ones(self.factors.shape, dtype=bool)
        return ~(np.abs(self.factors) * self.strain > float(limit))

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
        near = 1e-6 * float(np.abs(self.wavevectors).max(initial=0.0))  # (the same wave vector)
        gamma = {i for i, k in enumerate(self.wavevectors) if np.abs(k[:2]).max() <= near}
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
            seen = any(np.abs(k - self.wavevectors[i]).max() <= near for _, k in out)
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


def _resultants(resultants, eigen: bool = False) -> np.ndarray:
    """The six generalized stresses (N11, N22, N12, M11, M22, M12) of 3 or 6 values; zero
    only when eigenstrains load the plate (``eigen``)."""
    values = np.asarray(resultants, dtype=float).reshape(-1)
    if values.size not in (3, 6) or not np.all(np.isfinite(values)):
        raise ValueError("resultants: N11, N22, N12 (and M11, M22, M12), finite")
    out = np.zeros(6)
    out[: values.size] = values
    if not eigen and not np.any(out[:3]):
        raise ValueError("resultants: membrane forces that load the plate (N11, N22, N12), "
                         "or a change of temperature or of content")  # fmt: skip
    return out


def _held(held) -> list[int]:
    """The indices of the generalized strains held at zero (:data:`HELD`)."""
    if held is None:
        return []
    names = HELD.get(held, (held,)) if isinstance(held, str) else tuple(held)
    out = []
    for name in names:
        if name not in _NAMES:
            raise ValueError(f"held: 'plane', 'flat' or resultants among {list(_NAMES)}")
        out.append(_NAMES.index(name))
    return sorted(set(out))


def _changes(temperature, content) -> tuple[float, float]:
    """The changes of temperature and of content (0 when not given), finite."""
    out = tuple(0.0 if v is None else float(v) for v in (temperature, content))
    if not all(np.isfinite(out)):
        raise ValueError("temperature, content: finite changes")
    return out


def _mixed(stiffness, eigen, loads, held: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The generalized strains and the resultants of a plate of ``stiffness`` (6 x 6) held
    on the components ``held`` (their strains zero) and loaded by ``loads`` on the others,
    its eigenstrains of the resultants ``eigen`` held flat: ``Σ = K e + R``."""
    if np.any(loads[held]):
        raise ValueError("resultants: those of the held strains are their reactions (give "
                         "them as zero)")  # fmt: skip
    free = [i for i in range(6) if i not in held]
    strains = np.zeros(6)
    if free:
        strains[free] = np.linalg.solve(stiffness[np.ix_(free, free)], (loads - eigen)[free])
    return strains, stiffness @ strains + eigen


def _cell_eigenstrains(problem, materials, temperature: float, content: float):
    """The eigenstrains of the materials of the table of a plate problem (n x 6) under the
    changes of temperature and of content, the periodic displacement of the plate held
    flat under them (all dofs) and its resultants (6); None without any."""
    from morphogen.homogenization.fe import GAUSS, _thermal_forces
    from morphogen.homogenization.materials import material_table
    from morphogen.homogenization.poroelastic import swelling_materials

    if temperature == 0.0 and content == 0.0:
        return None
    table, m = problem.table, problem.mesh
    eigen = np.zeros((len(table.matrices), 6))
    if temperature != 0.0:
        if table.eigen is None or not np.any(table.eigen):
            raise ValueError("temperature: no phase of the plate expands (Material(expansion=...))")
        eigen += temperature * table.eigen
    if content != 0.0:
        if not any(mat.swelling is not None for mat in materials.values()):
            raise ValueError("content: no phase of the plate swells (Material(swelling=...))")
        swollen = material_table(m.phase, swelling_materials(materials), problem.physics,
                                 grains=m.cell, orientations=m.orientations)  # fmt: skip
        if not np.array_equal(swollen.mat, table.mat):
            raise RuntimeError("the swelling of the plate: its materials out of order")
        eigen += content * swollen.eigen
    gp, gw = GAUSS[m.order]
    forces, _ = _thermal_forces(m.nodes, m.elements, m.order, np.ascontiguousarray(table.mat),
                                table.matrices, eigen, gp, gw)  # fmt: skip
    held, _ = problem._solve(("plate",), forces)
    return eigen, held, problem._eigen_resultants(table.mat, table.matrices, eigen, forces)


def _layer_eigenstrain(layer, temperature: float, content: float) -> np.ndarray:
    """The eigenstrain of a layer of a laminate in its plane (11, 22 and the engineering
    shear 12) under the changes of temperature and of content, in the axes of the plate."""
    material = layer[1]
    euler = None
    if len(layer) == 3 and layer[2] is not None:
        euler = np.atleast_1d(np.asarray(layer[2], dtype=float))
        euler = np.array([euler[0], 0.0, 0.0]) if euler.size == 1 else euler
    total = np.zeros((3, 3))
    if temperature != 0.0:
        total += temperature * material.expansion_tensor(euler)
    if content != 0.0 and material.swelling is not None:
        swollen = dataclasses.replace(material, expansion=material.swelling)
        total += content * swollen.expansion_tensor(euler)
    return np.array([total[0, 0], total[1, 1], 2.0 * total[0, 1]])


def _cell_prestress(problem, materials, loads, holds, temperature: float, content: float):
    """The initial-stress matrix of the cell of a plate (a ``PlateProblem``) under the
    resultants ``loads`` on its free components, its generalized strains ``holds`` zero and
    the changes of temperature and of content (all dofs), the resultants that the plate
    takes, its generalized strains and the largest elastic strain of the prestress
    (:func:`~morphogen.homogenization.bifurcation.largest_strain`)."""
    from morphogen.homogenization.bifurcation import initial_stress_matrix, largest_strain

    eigen = _cell_eigenstrains(problem, materials, temperature, content)
    reference = np.zeros(6) if eigen is None else eigen[2]
    strains, sums = _mixed(problem.stiffness(), reference, loads, holds)
    # the fluctuation of the generalized strains, their strains of Kirchhoff and Love taken
    # at the points of integration
    prestress = problem.fluctuations() @ strains
    if eigen is None:
        geometric = initial_stress_matrix(problem, prestress, plate=strains).tocsr()
        return geometric, sums, strains, largest_strain(problem, prestress, plate=strains)
    geometric = initial_stress_matrix(problem, prestress + eigen[1], eigen[0],
                                      plate=strains).tocsr()  # fmt: skip
    scale = abs(initial_stress_matrix(problem, np.zeros_like(prestress), eigen[0])).max()
    if not abs(geometric).max() > 1e-9 * scale:
        raise ValueError("the prestress: nothing loads the plate (its eigenstrains free: hold "
                         "it in its plane, held='plane')")  # fmt: skip
    largest = largest_strain(problem, prestress + eigen[1], eigen[0], plate=strains)
    return geometric, sums, strains, largest


def _laminate_prestress(layers, loads, holds, temperature: float, content: float,
                        elements: int, degree: int):  # fmt: skip
    """The prestress of the layers of a laminate under its loading (as for
    :func:`laminate_buckling`): for each layer the constant and the linear parts of its
    stress in its plane, ``Q (e - ε*)`` and ``Q κ``, with the integrals of the products of
    the shapes over it and those times ``z``; and the resultants that it takes."""
    geometry, abd = _laminate_geometry(layers, elements, degree)
    free = [_layer_eigenstrain(layer, temperature, content) for layer in layers]
    reference, z0 = np.zeros(6), -0.5 * sum(float(layer[0]) for layer in layers)
    for layer, (q, _, _), a in zip(layers, geometry, free, strict=True):
        z1 = z0 + float(layer[0])
        reference[:3] -= q @ a * (z1 - z0)  # (the resultants of the laminate held flat)
        reference[3:] -= q @ a * (z1**2 - z0**2) / 2.0
        z0 = z1
    eigenloads = temperature != 0.0 or content != 0.0
    if eigenloads and not np.any(reference) and not any(np.any(a) for a in free):
        raise ValueError("temperature, content: no layer of the laminate expands or swells")
    strains, sums = _mixed(abd, reference, loads, holds)
    stresses = [(q @ (strains[:3] - a), q @ strains[3:], nn, znn)
                for (q, nn, znn), a in zip(geometry, free, strict=True)]  # fmt: skip
    if eigenloads:
        scale = max(float(np.abs(q @ a).max()) for (q, _, _), a in zip(geometry, free, strict=True))
        if not max(float(np.abs(np.r_[s0, s1]).max()) for s0, s1, _, _ in stresses) > 1e-9 * scale:
            raise ValueError("the prestress: nothing loads the laminate (its eigenstrains "
                             "free: hold it in its plane, held='plane')")  # fmt: skip
    return stresses, sums


def _laminate_geometric(stresses, k1: float, k2: float) -> np.ndarray:
    """The geometric stiffness ``∫ (k.σ⁰.k) N N dz`` of a laminate prestressed by
    ``stresses`` (:func:`_laminate_prestress`) at the wave vector ``(k1, k2)``, three
    unknowns per node."""
    geometric = np.zeros_like(stresses[0][2])
    for s0, s1, nn, znn in stresses:
        f0 = k1 * k1 * s0[0] + k2 * k2 * s0[1] + 2.0 * k1 * k2 * s0[2]
        f1 = k1 * k1 * s1[0] + k2 * k2 * s1[1] + 2.0 * k1 * k2 * s1[2]
        geometric += f0 * nn + f1 * znn
    return np.kron(geometric, np.eye(3))


def _prestress_loading(resultants, temperature, content, held):
    """The loading of the prestress of the waves of a plate (``resultants``, the changes of
    ``temperature`` and of ``content``, the strains ``held``): the resultants, the held
    components and the changes, or None without a load."""
    temperature, content = _changes(temperature, content)
    loads = _resultants([0.0, 0.0, 0.0] if resultants is None else resultants, eigen=True)
    holds = _held(held)
    if not np.any(loads) and temperature == 0.0 and content == 0.0:
        if holds:
            raise ValueError("held: with a change of temperature or of content")
        return None
    return loads, holds, temperature, content


def _homogenized_forces(stiffness: dict, loads, holds, temperature: float,
                        content: float) -> np.ndarray:  # fmt: skip
    """The resultants that the homogenized plate (``stiffness``, of
    :func:`~morphogen.homogenization.plates.plate_stiffness`) takes under its loading: those
    of its generalized strains held on ``holds`` and of its eigenstrains held flat (its
    ``thermal_resultants`` and ``swelling_resultants``)."""
    reference = np.zeros(6)
    for change, key, what in ((temperature, "thermal_resultants", "expands"),
                              (content, "swelling_resultants", "swells")):  # fmt: skip
        if change != 0.0:
            if stiffness.get(key) is None:
                raise ValueError(f"the prestress: no phase of the plate {what}")
            reference += change * np.asarray(stiffness[key], dtype=float)
    _, sums = _mixed(np.asarray(stiffness["tensor"], dtype=float), reference, loads, holds)
    return sums


def _factor_at(data: dict, k) -> tuple[np.ndarray, float]:
    """The lowest load factors of the Bloch modes of a plate cell at the wave vector ``k``
    (:func:`_factors`) and the bytes of the factorization of its stiffness."""
    tn = _bloch_operator(data["t"], data["periods"], k, 3)
    kc = _hermitian(tn.getH() @ data["stiffness"] @ tn)
    gc = _hermitian(tn.getH() @ data["geometric"] @ tn)
    modes = data["modes"]
    frac = np.asarray(k[:2], dtype=float) * data["size"][:2] / (2.0 * np.pi)
    if np.allclose(frac, np.round(frac), atol=1e-9):  # the translations: a node held
        keep = np.ones(kc.shape[0], dtype=bool)
        keep[[0, 1, 2]] = False
        index = np.flatnonzero(keep)
        kc, gc = kc[index][:, index], gc[index][:, index]
    lu = spd_lu(kc)  # (Hermitian positive definite: the pivots on its diagonal)
    inverse = LinearOperator(kc.shape, matvec=lu.solve, dtype=complex)
    count = min(modes + 2, kc.shape[0] - 2)
    ncv = min(kc.shape[0], max(4 * count + 1, 40))  # (the modes of ±k alike at X)
    mu = eigs(-gc, count, M=kc, Minv=inverse, which="LR", ncv=ncv,
              v0=_start(kc.shape[0]), return_eigenvectors=False).real  # fmt: skip
    floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
    top = np.sort(mu[mu > floor])[::-1][:modes]
    out = np.full(modes, np.nan)
    out[: top.size] = 1.0 / top
    return out, _factor_bytes(lu)


def _factors(stiffness, geometric, mesh: TetMesh, ks, modes: int) -> np.ndarray:
    """The lowest ``modes`` load factors of ``(K + λ K_G) φ = 0`` for the Bloch modes of a
    plate cell (periodic along x and y) at each wave vector: the inverses of the largest
    positive eigenvalues of ``-K_G φ = μ K φ`` (the Arnoldi iterations of ARPACK in complex
    arithmetic, with the factorization of ``K`` and forty vectors at least: at the corners of
    the zone the modes of ``k`` and ``-k`` are one, which twenty vectors may not resolve),
    the translations held at Γ and its images; NaN where fewer modes buckle. The wave
    vectors on threads (:func:`~morphogen.homogenization.bloch._over_wavevectors`)."""
    t, periods = _bloch_map(mesh, (0, 1))
    data = {"stiffness": stiffness.tocsr(), "geometric": geometric.tocsr(), "t": t,
            "periods": periods, "size": np.asarray(mesh.size, dtype=float),
            "modes": int(modes)}  # fmt: skip
    rows = _over_wavevectors(_factor_at, data, ks)
    return np.array(rows, dtype=float).reshape(len(rows), int(modes))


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
    temperature: float | None = None,
    content: float | None = None,
    held=None,
) -> PlateBuckling:
    """The linear buckling of a plate periodic in its plane under ``λ`` times the membrane
    ``resultants`` (N11, N22, N12, and M11, M22, M12 if given: forces and moments per unit
    length, negative in compression) and the changes of ``temperature`` and of ``content``
    (the expansions and the swellings of its phases), its generalized strains ``held`` at
    zero (:data:`HELD`: ``"plane"``, restrained in its plane; ``"flat"``; or components
    named by their resultants, whose given values are then zero), for the Bloch modes of the
    wave vectors of ``path``
    (corners of the zone of its plane, Γ–X–M–Γ by default, ``points`` per segment; or an
    array of wave vectors in its plane): the lowest ``modes`` load factors at each. The
    ``sample`` is the cell of the plate through its whole thickness, normal to ``z`` (a
    :class:`~morphogen.mesh.tetra.TetMesh` of its box, such as those of
    :func:`~morphogen.homogenization.plates.plate_cell`, or a voxel image cut into six
    tetrahedra per voxel, keeping ``phases``), its elements of ``order`` 1 or 2 (the
    geometric stiffness of straight elements). Void phases are left out. The prestress is
    the periodic linear solution of the cell under the loading, the faces free — with the
    stresses of the mismatch of the eigenstrains of its phases; the buckling of long waves
    is the global buckling of the plate (its load falls to zero at Γ), its local modes the
    minima of the bands (:meth:`PlateBuckling.minima`) and the corners of the zone
    (:meth:`PlateBuckling.corners`)."""
    from morphogen.homogenization.plates import PlateProblem

    temperature, content = _changes(temperature, content)
    eigenloads = temperature != 0.0 or content != 0.0
    loads = _resultants(resultants, eigen=eigenloads)
    holds = _held(held)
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
    geometric, sums, strains, strain = _cell_prestress(problem, materials, loads, holds,
                                                       temperature, content)  # fmt: skip
    factors = _factors(problem._stiffness().tocsr(), geometric, cell, ks, int(modes))
    lowest = float(np.nanmin(factors)) if np.any(np.isfinite(factors)) else np.nan
    if lowest * strain > SMALL_STRAIN:
        log.warning(
            "plate_buckling: its lowest load factor, %.4g, strains the cell by %.3g (the "
            "largest norm of its elastic strain), beyond the small strains of the linear "
            "buckling (%g): it bounds nothing physical (the surface modes of a free bimetal); "
            "the plate yields, or buckles otherwise, first",
            lowest,
            lowest * strain,
            SMALL_STRAIN,
        )
    return PlateBuckling(ks, dist, factors, labels, sums, strains, temperature, content, strain)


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
    temperature: float | None = None,
    content: float | None = None,
    held=None,
) -> np.ndarray:
    """The lowest ``modes`` load factors of the linear buckling of a laminate (``layers``
    as for :func:`~morphogen.homogenization.bloch.laminate_waves`: from the lower face,
    ``(thickness, material)`` or ``(thickness, material, orientation)``) under ``λ`` times
    the membrane ``resultants`` (N11, N22, N12, and M11, M22, M12 if given) and the changes
    of ``temperature`` and of ``content``, its generalized strains ``held`` at zero (as
    for :func:`plate_buckling`), at wave vectors of its plane (n x 2 or n x 3): its modes
    ``u = U(z) exp(i k.x)`` by semi-analytical finite elements across its thickness, the
    prestress of each layer that of the classical theory of laminates (``Q (e + z kappa -
    ε*)``, ``ε*`` the eigenstrain of the layer in its plane, the generalized strains those
    of the loading), its geometric stiffness ``∫ (k.σ⁰.k) N N dz``. Infinite where nothing
    buckles (in tension, at ``k = 0``). The minimum over the wave vectors of a sandwich of a
    soft core is the wrinkling of its faces."""
    temperature, content = _changes(temperature, content)
    eigenloads = temperature != 0.0 or content != 0.0
    loads = _resultants(resultants, eigen=eigenloads)
    holds = _held(held)
    if int(elements) < 1 or int(degree) < 1:
        raise ValueError("laminate_buckling: one element of degree 1 at least per layer")
    parts, _ = _laminate_matrices(layers, int(elements), int(degree), density=False)
    stresses, _ = _laminate_prestress(layers, loads, holds, temperature, content, int(elements),
                                      int(degree))  # fmt: skip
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
        mu = eigh(-_laminate_geometric(stresses, k1, k2), 0.5 * (stiff + stiff.conj().T),
                  eigvals_only=True)  # fmt: skip
        floor = 1e-10 * max(float(np.abs(mu).max()), 1e-300)
        lam = np.sort(1.0 / mu[mu > floor])
        out[i, : min(count, lam.size)] = lam[:count]
    return out


@without_blas_threads  # (small dense problems, many of them)
def homogenized_buckling(stiffness: dict, resultants, wavevectors, *, shear: bool = True,
                         temperature: float | None = None, content: float | None = None,
                         held=None) -> np.ndarray:  # fmt: skip
    """The load factors of the global buckling of the homogenized plate (``stiffness``: the
    result of :func:`~morphogen.homogenization.plates.plate_stiffness`, with its transverse
    shear for ``shear``) under ``λ`` times the membrane ``resultants`` (N11, N22, N12) and
    the changes of ``temperature`` and of ``content`` (its ``thermal_resultants`` and
    ``swelling_resultants``), its generalized strains ``held`` at zero (as for
    :func:`plate_buckling`; the membrane forces then those that the plate takes), at
    wave vectors of its plane: the membrane forces load the deflection ``W`` of a wave
    alone, ``λ(k) = 1 / ((-N:k⊗k) [K(k)^-1]_WW)`` with ``K(k)`` the stiffness of the plane
    wave of :func:`~morphogen.homogenization.plates.plate_waves` — Kirchhoff and Love's
    ``D(k) k^2 / (-N:k⊗k / k^2)``, and with the shear of Reissner and Mindlin the bending
    and the shear in series, whose shear crimping ``F`` bounds the load as ``k`` grows
    (Allen's sandwich). Infinite in tension and at ``k = 0``: one factor per wave vector."""
    from morphogen.homogenization.plates import _wave_operator

    temperature, content = _changes(temperature, content)
    loads = _resultants(resultants, eigen=temperature != 0.0 or content != 0.0)
    if np.any(loads[3:]):
        raise ValueError("homogenized_buckling: membrane forces only (N11, N22, N12)")
    use_shear = bool(shear) and stiffness.get("shear_stiffness") is not None
    abd = np.asarray(stiffness["tensor"], dtype=float)
    sums = _homogenized_forces(stiffness, loads, _held(held), temperature, content)
    c = abd
    if use_shear:
        c = np.zeros((8, 8))
        c[:6, :6] = abd
        c[6:, 6:] = np.asarray(stiffness["shear_stiffness"], dtype=float)
    n11, n22, n12 = sums[:3]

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
