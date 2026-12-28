"""Bloch waves of a periodic cell under load: band gaps that a load moves, opens or closes,
and the instabilities that they announce, in finite strains.

A soft or slender cell deforms so much under its load that its waves are no longer those of
its natural state: its geometry changes, its members carry stresses that stiffen or soften
them, its material stiffens or softens, and it may have buckled into another pattern. Small
waves then ride on a large static deformation.

**The waves.** Along a loading path of the periodic element in finite strains
(:class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem`), a converged state is an
equilibrium ``F⁰(X) = I + H + ∇w(X)`` of the cell, ``w`` periodic on its reference
configuration. A small motion ``v(X) exp(i ω t)`` about it obeys the linearized equations on
that configuration,

    Div(A⁰ : ∇v) + ρ₀ ω² v = 0,        A⁰ = ∂P/∂F (F⁰),

``P`` the first Piola-Kirchhoff stress and ``ρ₀`` the density of the reference
configuration, both periodic on the reference cell. Its waves are thus Bloch waves of the
*reference* cell, ``v(X + n∘L) = v(X) exp(i k·(n∘L))``, and their problem that of
:func:`~morphogen.homogenization.bloch.band_structure` with the consistent tangent of the
state in place of the stiffness,

    T(k)ᴴ K⁰ T(k) φ = ω² T(k)ᴴ M T(k) φ,        K⁰ = ∫ ∇N · A⁰ · ∇N dV₀,

``M`` the mass of the reference cell. The tangent holds the current geometry, the
stiffness of the deformed material and the geometric stiffness of the stresses together:
nothing is linearized about the natural state, as the prestress of the plates of
:func:`~morphogen.homogenization.bloch.plate_band_structure` is. A wave vector ``k`` of the
reference cell is ``k⁰ = (I + H)⁻ᵀ k`` in space; the frequencies are the same, and so are
the band gaps (Bertoldi & Boyce 2008; Wang, Shan & Bertoldi 2013).

**Instabilities.** ``K⁰`` need not be positive definite: a wave of ``ω² < 0`` grows instead
of oscillating, and the state is unstable against it. The first wave vector at which ``ω²``
vanishes along the path gives the period of the pattern into which an infinite medium
buckles (Geymonat, Müller & Triantafyllidis 1993), whatever the number of cells in the
sample: ``k = (π/L, π/L)`` doubles the period along both axes; ``k → 0`` is a macroscopic
instability, the loss of ellipticity of the homogenized medium. The eigenvalues are given
with their signs (:attr:`LoadedBands.squares`), those of a shift moved below the lowest one:
its factorization has no negative pivot then, which Sylvester's law of inertia reads.

**What the load may be.** The phases must respond elastically to a small vibration about the
loaded state: hyperelastic ones, and linear elastic ones (Hencky's elasticity in finite
strains). A phase that has flowed plastically vibrates along its elastic unloading, not
along the tangent of its loading: such phases are refused rather than given the wrong
waves, and likewise those that soften (the damaged ones, the Mullins effect). So are the
viscoelastic ones, whose moduli depend on the frequency of the wave.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigs

from morphogen._sparse import spd_lu
from morphogen.homogenization.bloch import (
    DISPLACEMENTS,
    BandStructure,
    _bloch_map,
    _bloch_operator,
    _check_plane,
    _displacements,
    _factor_bytes,
    _hermitian,
    _over_wavevectors,
    _path,
    _start,
    mass_matrix,
    voxel_tet_mesh,
)
from morphogen.homogenization.materials import Material
from morphogen.homogenization.paths import LoadingPath, PathResult
from morphogen.image import VoxelImage
from morphogen.mesh.tetra import TetMesh

#: The waves of :func:`loaded_band_structure`: those of the solid, or in the plane of a cell
#: invariant along the third axis those polarized in it and the antiplane ones
WAVES = tuple(DISPLACEMENTS)
#: Squared frequencies below this share of that of the elements (the ratio of the diagonals of
#: the stiffness and the mass) are the zeros of the rigid translations, to their rounding
_ZERO = 1e-10


@dataclass
class LoadedBands:
    """The Bloch waves of a cell at states of a loading path: the ``times`` of the states
    (the first the natural one if it was asked), their macroscopic ``strain`` (states x 6,
    the components ``H_11, H_22, H_33, H_23, H_13, H_12`` of the displacement gradient) and
    nominal ``stress``, the band structure of each (``states``, its unstable waves at a zero
    frequency), the squared angular frequencies with their signs (``squares``: states x wave
    vectors x bands, increasing) and the response of the cell along the whole path
    (``response``)."""

    times: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    states: list[BandStructure]
    squares: np.ndarray
    waves: str = "elastic"
    response: PathResult | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, i) -> BandStructure:
        return self.states[i]

    @property
    def stable(self) -> np.ndarray:
        """Whether each state is stable against every wave of the wave vectors asked."""
        return ~np.any(self.squares < 0.0, axis=(1, 2))

    def _softest(self) -> np.ndarray:
        """The lowest squared frequency of each state and wave vector but the zeros of the
        rigid translations at ``k = 0``."""
        out = self.squares[:, :, 0].copy()
        rigid = len(DISPLACEMENTS[self.waves])
        ks = self.states[0].wavevectors
        for j in np.flatnonzero(np.all(ks == 0.0, axis=1)):
            for i, row in enumerate(self.squares[:, j]):
                left = np.sort(row[np.argsort(np.abs(row))[rigid:]])
                out[i, j] = left[0] if left.size else np.inf
        return out

    def instability(self) -> tuple[float, np.ndarray] | None:
        """The first instability met along the path: its time (that at which a squared
        frequency vanishes, interpolated between the states) and its wave vector, among those
        asked; ``None`` where every state is stable. The closer the states, the better the
        time."""
        from morphogen.homogenization.bifurcation import _crossing

        lowest = self._softest()
        first = None
        for j, row in enumerate(lowest.T):
            negative = np.flatnonzero(row < 0.0)
            if not negative.size:
                continue
            i = int(negative[0])
            t = float(self.times[0]) if i == 0 else _crossing(self.times, row, i)
            if first is None or t < first[0]:
                first = (t, self.states[0].wavevectors[j].copy())
        return first

    def gaps(self, relative: float = 1e-3) -> list[dict]:
        """The band gaps of the states (:meth:`~morphogen.homogenization.bloch.BandStructure.
        gaps`), a row for each: the ``state`` and its ``time``, the band ``below`` the gap,
        its edges ``low`` and ``high`` (angular frequencies) and its ``width`` over its
        middle."""
        return [
            {"state": i, "time": float(self.times[i]), "below": n, "low": low, "high": high,
             "width": 2.0 * (high - low) / (high + low)}
            for i, bands in enumerate(self.states)
            for n, low, high in bands.gaps(relative)
        ]  # fmt: skip

    def plot(self, ax=None, *, against=None, scale: float = 1.0, ylabel: str = "ω"):
        """Draw the band gaps along the path (matplotlib, without pyplot): at each state the
        gaps as bars, the ranges of the bands between them left white, the unstable states
        hatched. ``against``: the values of the axis of abscissas (by default the times; a
        column of :attr:`strain` for a strain). Returns the axes."""
        x = np.asarray(self.times if against is None else against, dtype=float)
        if x.shape != (len(self.states),):
            raise ValueError(f"plot: a value per state ({len(self.states)})")
        if ax is None:
            from morphogen.viz.figures import _figure

            ax = _figure(5.0, 4.0).subplots()
        step = np.diff(np.sort(x))
        width = 0.8 * float(step.min()) if step.size and step.min() > 0 else 0.8
        top = max(float(b.frequencies.max()) for b in self.states) * scale
        for value, bands, stable in zip(x, self.states, self.stable, strict=True):
            for _, low, high in bands.gaps():
                ax.bar(value, (high - low) * scale, width, bottom=low * scale, color="C0")
            if not stable:
                ax.bar(value, top, width, color="none", edgecolor="0.7", hatch="//", lw=0)
        ax.set_ylim(0.0, top)
        ax.set_xlabel("time of the path" if against is None else "")
        ax.set_ylabel(ylabel)
        return ax


def _positive_definite(lu) -> bool:
    """Whether the Hermitian matrix of a sparse LU factorization that took its pivots on the
    diagonal is positive definite: none of its pivots is negative (Sylvester's inertia)."""
    return bool(np.array_equal(lu.perm_r, lu.perm_c) and np.all(lu.U.diagonal().real > 0.0))


def _squares_at(data: dict, k) -> tuple[np.ndarray, float]:
    """The lowest squared Bloch frequencies of a cell at the wave vector ``k``, negative
    ones included, and the bytes of the factorization of its shifted matrix (its pivots
    read)."""
    tn = _bloch_operator(data["t"], data["periods"], k, data["nd"])
    kc = _hermitian(tn.getH() @ data["stiffness"] @ tn)
    mc = _hermitian(tn.getH() @ data["mass"] @ tn)
    size, n = kc.shape[0], data["bands"]
    if n + 4 > size - 2:  # (too few unknowns for ARPACK: all the values)
        return eigh(kc.toarray(), mc.toarray(), eigvals_only=True)[:n], 32.0 * size * size
    sigma = data["sigma"]
    for _ in range(40):
        lu = spd_lu(kc - sigma * mc)
        if _positive_definite(lu):
            break
        sigma *= 4.0  # an unstable state: the shift below its lowest squared frequency
    else:
        raise RuntimeError("loaded_band_structure: no bound below the squared frequencies")
    inverse = LinearOperator(kc.shape, matvec=lu.solve, dtype=complex)
    values = eigs(kc, n + 4, mc, sigma=sigma, OPinv=inverse, return_eigenvectors=False,
                  ncv=min(size, max(2 * n + 9, 40)), v0=_start(size))  # fmt: skip
    return np.sort(values.real)[:n], 2.0 * _factor_bytes(lu)


def _elastic_phases(materials: dict[int, Material], phases) -> None:
    """Refuse the phases whose small vibrations about a loaded state are not elastic."""
    for p in phases:
        m = materials[p]
        if m.hyperelasticity is not None and m.hyperelasticity.mullins is None:
            m = replace(m, hyperelasticity=None)  # what else makes it nonlinear?
        if m.void or not m.nonlinear:
            continue
        raise ValueError(
            f"loaded_band_structure: phase {p} is neither linear elastic nor hyperelastic "
            "without viscosity or softening: a small vibration about its loaded state does not "
            "follow the tangent of its loading"
        )


def _loaded_path(sample, path, waves: str):
    """The path of wave vectors when none is given: a load that does not treat the axes alike
    leaves X and Y different, hence Γ–X–M–Y–Γ in the plane of a cell one voxel thick, and
    Γ–X–M–Y–Γ–Z–R–Γ otherwise."""
    if path is not None:
        return path
    planar = isinstance(sample, VoxelImage) and sample.shape[2] == 1
    if planar or waves != "elastic":
        return ("G", "X", "M", "Y", "G")
    return ("G", "X", "M", "Y", "G", "Z", "R", "G")


def loaded_band_structure(
    sample,
    materials: dict[int, Material],
    loading,
    path=None,
    *,
    at=None,
    bands: int = 12,
    points: int = 12,
    order: int = 2,
    phases=None,
    waves: str = "elastic",
    control=None,
    **options,
) -> LoadedBands:
    """The lowest ``bands`` Bloch frequencies of a periodic cell at states of a ``loading``
    path in finite strains (see the module): the cell (a
    :class:`~morphogen.mesh.tetra.TetMesh`, or a :class:`~morphogen.image.VoxelImage` cut
    into six tetrahedra per voxel, keeping ``phases``) of elastic and hyperelastic
    ``materials`` with a density, that of the reference configuration; ``loading`` a
    :class:`~morphogen.homogenization.paths.LoadingPath`, its mapping or its text
    (``"t=0,1 n=8 E11=0,-0.1"``: the components not given free of stress), followed by
    :class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem` with periodic conditions
    (``options``: its options, such as ``solver``, ``newton_tol`` or
    ``integration="bbar"``, for nearly incompressible phases).

    ``path``: corners of the Brillouin zone of the reference cell (``points`` wave vectors per
    segment) or an array of wave vectors, by default Γ–X–M–Y–Γ in the plane of an image one
    voxel thick and Γ–X–M–Y–Γ–Z–R–Γ otherwise. ``at``: the times of the states, ends of steps
    of the path; by default the natural state and the end of each segment; ``"steps"``, the
    end of each planned step. ``waves``: ``"elastic"``, or for a cell invariant along z loaded
    in its plane the waves polarized in the plane (``"plane"``) or across it (``"shear"``).
    ``control``: an :class:`~morphogen.homogenization.nonlinear.ArcLength` for the cells
    that snap; every converged step is then a state. Returns :class:`LoadedBands`; the
    frequencies are in the units of the materials and of the cell (``ω² = stress / (density ×
    length²)``)."""
    from morphogen.homogenization.nonlinear import NonlinearFEProblem

    if waves not in WAVES:
        raise ValueError(f"waves: one of {WAVES}, got {waves!r}")
    loading = (
        LoadingPath.parse(loading) if isinstance(loading, str) else LoadingPath.from_spec(loading)
    )
    planned = loading.schedule()
    if control is not None:
        if at is not None:
            raise ValueError("at: the states of an arc length are its converged steps")
        wanted = None
    elif at is None:
        wanted = np.asarray(loading.times)
    elif isinstance(at, str):
        if at != "steps":
            raise ValueError(f"at: 'steps' or times of the path, got {at!r}")
        wanted = np.concatenate([[loading.times[0]], planned])
    else:
        wanted = np.unique(np.asarray(at, dtype=float).ravel())
        known = np.concatenate([[loading.times[0]], planned])
        missing = [
            float(t) for t in wanted if not np.isclose(t, known, rtol=1e-9, atol=1e-12).any()
        ]
        if missing or not wanted.size:
            raise ValueError(f"at: times {missing} are not ends of the steps of the path")
    path = _loaded_path(sample, path, waves)
    if waves != "elastic":
        _check_plane(sample, path, points, waves)
        out_of_plane = [i for i in (2, 3, 4) if np.any(np.asarray(loading.values)[:, i] != 0.0)]
        if out_of_plane and any(i != 2 for i in out_of_plane):
            raise ValueError(f"waves {waves!r}: a load in the plane of the cell (its shears 23 "
                             "and 31 zero); under another one: 'elastic'")  # fmt: skip
    mesh = voxel_tet_mesh(sample, phases) if isinstance(sample, VoxelImage) else sample
    if not isinstance(mesh, TetMesh):
        raise TypeError("loaded_band_structure: a periodic cell (a TetMesh or a VoxelImage)")
    if int(order) not in (1, 2):
        raise ValueError("order: 1 or 2")
    mesh = mesh.quadratic().straight() if int(order) == 2 else mesh.linear()
    present = sorted({int(p) for p in mesh.phase})
    _elastic_phases(materials, [p for p in present if p in materials])
    if isinstance(sample, VoxelImage) and sample.shape[2] == 1:
        options.setdefault("solver", "direct")  # (one layer: factorized fast at any size, and
        # a state past an instability needs no positive tangent)
    options = {"tangent": "symmetric", **options}
    problem = NonlinearFEProblem(mesh, materials, "periodic", kinematics="finite", **options)
    if problem.empty:
        raise ValueError("loaded_band_structure: no material in the cell")
    mesh = problem.mesh
    missing = sorted({int(p) for p in mesh.phase if materials[int(p)].density is None})
    if missing:
        raise ValueError(f"loaded_band_structure: give the density of phase(s) {missing}")
    density = np.array([materials[int(p)].density for p in mesh.phase], dtype=float)
    nd = len(DISPLACEMENTS[waves])
    ks, dist, labels = _path(mesh, path, points)
    t, periods = _bloch_map(mesh)
    count = int(bands)
    if not 0 < count < t.shape[1] * nd:
        raise ValueError(
            f"loaded_band_structure: between 1 and {t.shape[1] * nd - 1} bands, got {bands}"
        )
    natural = _displacements(problem._stiffness().tocsr(), waves)
    mass = sp.kron(mass_matrix(mesh, density), sp.identity(nd), format="csr")
    scale = float(np.median(natural.diagonal()) / np.median(mass.diagonal()))
    data = {"mass": mass, "t": t, "periods": periods, "nd": nd, "bands": count,
            "sigma": -1e-6 * scale}  # fmt: skip
    record: dict = {"times": [], "strain": [], "squares": []}

    def add(time, strain, stiffness):
        rows = _over_wavevectors(_squares_at, {**data, "stiffness": stiffness}, ks)
        squares = np.array(rows, dtype=float).reshape(len(rows), count)
        squares[np.abs(squares) <= _ZERO * scale] = 0.0
        record["times"].append(float(time))
        record["strain"].append(np.asarray(strain, dtype=float).copy())
        record["squares"].append(np.sort(squares, axis=1))

    if wanted is None or np.isclose(loading.times[0], wanted, rtol=1e-9, atol=1e-12).any():
        add(loading.times[0], np.zeros(6), natural)

    def monitor(state):
        if wanted is None or np.isclose(state.time, wanted, rtol=1e-9, atol=1e-12).any():
            tangent = state.disc.full_tangent(state.tangent, state.wts)
            add(state.time, state.strain, _displacements(tangent, waves))

    response = problem.run(loading, name="loading", monitor=monitor, control=control)
    times, squares = np.array(record["times"]), np.array(record["squares"])
    stress = np.array([response.stress[int(np.argmin(np.abs(response.times - v)))]
                       for v in times]).reshape(-1, 6)  # fmt: skip
    states = [BandStructure(ks, dist, np.sqrt(np.clip(s, 0.0, None)), labels) for s in squares]
    return LoadedBands(times, np.array(record["strain"]), stress, states, squares, waves, response)
