"""The dynamic mass density of a cell with soft resonators: its resonances, and the band gaps
where the density is negative.

In a stiff matrix that holds soft inclusions, or heavy ones in a soft coat, a wave may be much
longer than the cell in the matrix while the inclusions resonate. At the leading order of the
homogenization of such a contrast (Auriault & Bonnet 1985; Auriault & Boutin 2012), the matrix
moves over a cell like a rigid body, with the displacement ``U``, and carries the stiffness of
the composite; the inclusions ride on it, ``u = U + v`` with ``v = 0`` on the matrix:

    div(C : grad v) + omega^2 rho (U + v) = 0      in the inclusions, v = 0 on the matrix,
    rho*(omega) U = < rho (U + v) >.

The density of the homogenized medium is then a tensor that depends on the frequency. With the
modes ``phi_n`` of the inclusions, the matrix held (frequencies ``omega_n``, masses that they
move ``g_n = int rho phi_n``, ``phi_n`` of unit modal mass),

    rho*(omega) = <rho> I + sum_n omega^2 / (omega_n^2 - omega^2) g_n (x) g_n / V.

Between two resonances the density along a direction only grows with the frequency, from minus
infinity just above ``omega_n`` through zero: over that interval it is negative and no wave that
moves along this direction propagates, whatever its direction of travel: the band gap of local
resonance (Liu, Chan & Sheng 2005), here from one modal analysis of the inclusions instead of the
Bloch waves of the cell. With the effective stiffness ``C*`` of the composite, the waves are
those of ``k^2 C*_ijkl n_j n_l p_k = omega^2 rho*_ij(omega) p_j``.

The theory holds while the wave is long in the matrix and the matrix does not deform within the
cell: a thin matrix between large inclusions bends before they resonate.
:func:`~morphogen.homogenization.bloch.band_structure` makes no such assumption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from morphogen.homogenization.condensed import cell_mesh, direction_of, loss_factors_of
from morphogen.homogenization.materials import Material

#: A mode that moves less than this share of the mass of the cell opens no gap
_SHARE = 1e-6
#: Two gaps closer than this fraction of their frequency are one
_MERGED = 1e-3


@dataclass
class DynamicDensity:
    """The dynamic density of a cell: ``density`` (frequencies x 3 x 3, complex with losses) at
    the angular ``frequencies``; ``static`` its mean density; the ``resonances`` of its
    inclusions without their losses, the matrix held, and the mass that each moves along x, y
    and z as a share of that of the cell (``shares``, modes x 3); ``correction`` what the
    modes left out add, times ``omega^2``."""

    frequencies: np.ndarray
    density: np.ndarray
    static: float
    resonances: np.ndarray
    masses: np.ndarray
    correction: np.ndarray

    @property
    def shares(self) -> np.ndarray:
        return self.masses**2 / self.static

    def at(self, omega) -> np.ndarray:
        """The density without losses at the frequencies ``omega`` (... x 3 x 3), from the
        modes: exact far below the last of them."""
        square = np.asarray(omega, dtype=float)[..., None] ** 2
        with np.errstate(divide="ignore"):
            weights = square / (self.resonances**2 - square)
        return (
            self.static * np.eye(3)
            + np.einsum("...n,ni,nj->...ij", weights, self.masses, self.masses)
            + square[..., None] * self.correction
        )

    def gaps(self, direction="P", *, axis: int = 0) -> list[tuple[float, float]]:
        """The intervals of the frequencies where the density along ``direction`` (a vector;
        ``"P"``: the ``axis``, ``"S"``: across it) is negative, without losses: from a
        resonance to the zero of the density above it, up to the last of the modes computed."""
        from scipy.optimize import brentq

        d = direction_of(direction, axis, "dynamic density")
        moved = (self.masses @ d) ** 2
        poles = self.resonances[moved > _SHARE * self.static]

        def along(omega):
            return float(d @ self.at(omega) @ d)

        gaps: list[tuple[float, float]] = []
        for i, pole in enumerate(poles):
            low = float(pole) * (1.0 + 1e-9)
            high = float(poles[i + 1] if i + 1 < poles.size else self.resonances[-1])
            high *= 1.0 - 1e-9
            if high <= low or not along(low) < 0.0 < along(high):
                continue
            end = float(brentq(along, low, high, rtol=1e-12))
            if gaps and pole - gaps[-1][1] <= _MERGED * pole:  # two modes that the symmetry
                gaps[-1] = (gaps[-1][0], end)  # of the inclusion makes one, split by the mesh
            else:
                gaps.append((float(pole), end))
        return gaps

    def wavenumbers(self, stiffness, direction="P", *, axis: int = 0) -> np.ndarray:
        """The complex wavenumbers (frequencies x 3) of the waves of the medium of this density
        and of the effective ``stiffness`` (6 x 6) that travel along the ``axis``, or along
        ``direction`` if a vector (``exp(-i k x)``: ``Im k <= 0`` is their decay): the most
        longitudinal one, then the transverse ones, that along the first axis across first."""
        from morphogen.homogenization.attenuation import christoffel

        n = direction_of(direction, axis, "dynamic density")
        gamma = christoffel(stiffness, n)
        across = np.eye(3)[int(np.argmin(np.abs(n)))]
        out = np.empty((self.frequencies.size, 3), dtype=complex)
        for i, omega in enumerate(self.frequencies):
            squares, p = sla.eig(omega**2 * np.linalg.solve(gamma, self.density[i]))
            k = np.sqrt(squares.astype(complex))
            k = np.where((k.imag > 0) | ((k.imag == 0) & (k.real < 0)), -k, k)
            p = p / np.linalg.norm(p, axis=0)
            first = int(np.argmax(np.abs(n @ p)))
            others = [j for j in range(3) if j != first]
            others.sort(key=lambda j: -abs(across @ p[:, j]))
            out[i] = k[[first, *others]]
        return out

    def plot(self, ax=None, *, direction="P", axis: int = 0, scale: float = 1.0,
             xlabel: str = "angular frequency", limit: float = 5.0):  # fmt: skip
        """The density along ``direction`` over the mean one against the frequency (times
        ``scale``), its band gaps shaded; cut at ``+-limit``."""
        if ax is None:
            from matplotlib.figure import Figure

            ax = Figure(figsize=(5.6, 4.0), layout="constrained").subplots()
        d = direction_of(direction, axis, "dynamic density")
        ratio = np.einsum("i,fij,j->f", d, self.density, d) / self.static
        real = np.where(np.abs(ratio.real) > limit, np.nan, ratio.real)
        x = self.frequencies * scale
        ax.axhline(0.0, color="0.4", lw=0.8)
        for low, high in self.gaps(direction, axis=axis):
            if low * scale < x.max():
                ax.axvspan(low * scale, min(high * scale, x.max()), color="0.88", lw=0)
        ax.plot(x, real, color="#4c78a8", label="ρ*/⟨ρ⟩")
        if np.any(np.abs(ratio.imag) > 1e-9):
            ax.plot(x, np.clip(-ratio.imag, None, limit), "--", color="#e45756", label="−Im ρ*/⟨ρ⟩")
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(-limit, limit)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("dynamic density / mean density")
        ax.legend(loc="best", fontsize=8)
        return ax


def dynamic_density(
    sample,
    materials: dict[int, Material],
    frequencies=None,
    *,
    matrix=0,
    modes: int = 24,
    order: int | None = None,
    phases=None,
    loss_factors=None,
    dtemp: float = 0.0,
    integration: str = "full",
) -> DynamicDensity:
    """The dynamic density of a periodic cell (a :class:`~morphogen.mesh.tetra.TetMesh` of its
    box or a voxel image) whose phase (or phases) ``matrix`` moves as a rigid body, by finite
    elements: at the angular ``frequencies`` by a solution at each, with the complex moduli of
    the viscoelastic phases (at the change of temperature ``dtemp``) and the ``loss_factors``
    (``{phase: eta}``) of others; and the ``modes`` lowest resonances of the other phases without
    their losses, whose band gaps are :meth:`DynamicDensity.gaps`. Without ``frequencies``, 200 of
    them up to twice the end of the first gap (or up to the last resonance), from the modes.
    ``order`` 1 or 2: that of the elements (that of the mesh by default); soft coats are often
    nearly incompressible: take 2."""
    from morphogen.homogenization.bloch import mass_matrix
    from morphogen.homogenization.fe import FEElasticProblem, assemble, periodic_map
    from morphogen.homogenization.harmonic import _frequencies, complex_laws, viscous_rows

    what = "dynamic_density"
    mesh = cell_mesh(sample, order, phases, what)
    held = sorted({int(p) for p in np.atleast_1d(matrix)})
    problem = FEElasticProblem(mesh, materials, "periodic", integration=integration)
    if problem.empty:
        raise ValueError(f"{what}: no material carries the mesh")
    m = problem.mesh
    present = {int(p) for p in np.unique(m.phase)}
    if not set(held) & present:
        raise ValueError(f"{what}: matrix: no element of the phase(s) {held}")
    if not present - set(held):
        raise ValueError(f"{what}: only the matrix: its density does not depend on the frequency")
    if any(materials[p].density is None or not materials[p].density > 0.0 for p in present):
        raise ValueError(f"{what}: give the density of each solid phase")
    rho = np.array([float(materials[int(p)].density) for p in m.phase])
    nodes, masters, _ = periodic_map(m)
    nodes = sp.csr_matrix(nodes)
    rigid = np.unique(m.elements[np.isin(m.phase, held)])
    tied = np.asarray(np.abs(nodes[rigid]).sum(axis=0)).ravel() > 0.0
    free = np.flatnonzero(np.repeat(~tied, 3))
    if free.size == 0:
        raise ValueError(f"{what}: no node of the inclusions is free of the matrix: refine")
    t = sp.kron(nodes, sp.identity(3)).tocsr()
    mass = (t.T @ sp.kron(mass_matrix(m, rho), sp.identity(3)).tocsr() @ t).tocsr()
    unit = np.tile(np.eye(3), (masters.size, 1))
    pull = np.asarray(mass @ unit)
    volume = float(m.box_volume)
    total = float(unit[:, 0] @ pull[:, 0])
    pull = pull[free]
    inside = mass[free][:, free].tocsc()

    def stiffness(laws):
        k = assemble(m, 3, problem.mat, np.ascontiguousarray(laws), problem.integration)
        return (t.T @ k @ t).tocsr()[free][:, free].tocsc()

    elastic = stiffness(np.asarray(problem.table.matrices, dtype=float))
    factor = spla.splu(elastic)
    modes = min(int(modes), free.size - 2)
    if modes < 1:
        raise ValueError(f"{what}: modes: at least one, on more than two free nodes")
    solve = spla.LinearOperator(elastic.shape, matvec=factor.solve, dtype=float)
    start = np.random.default_rng(0).normal(size=free.size)
    squares, shapes = spla.eigsh(elastic, modes, inside, sigma=0.0, OPinv=solve, v0=start)
    rank = np.argsort(squares)
    squares, shapes = squares[rank], shapes[:, rank]
    moved = shapes.T @ pull / np.sqrt(volume)
    static = np.asarray(pull.T @ factor.solve(pull)) / volume
    correction = static - np.einsum("n,ni,nj->ij", 1.0 / squares, moved, moved)
    result = DynamicDensity(np.zeros(0), np.zeros((0, 3, 3)), total / volume, np.sqrt(squares),
                            moved, 0.5 * (correction + correction.T))  # fmt: skip
    viscous = viscous_rows(problem, materials)
    factors = loss_factors_of(problem, loss_factors, what)
    lossless = not viscous and not np.any(factors.imag)
    if frequencies is None:
        ends = [g[0][1] for g in (result.gaps(np.eye(3)[a]) for a in range(3)) if g]
        top = min(2.0 * min(ends), result.resonances[-1]) if ends else result.resonances[-1]
        freqs = np.linspace(top / 200.0, top, 200)
        if lossless:
            result.frequencies, result.density = freqs, result.at(freqs)
            return result
    else:
        freqs = _frequencies(frequencies)
    density = np.empty((freqs.size, 3, 3), dtype=complex)
    fixed = elastic
    if not lossless and not viscous:
        fixed = stiffness(problem.table.matrices * factors.real[:, None, None]) + 1j * stiffness(
            problem.table.matrices * factors.imag[:, None, None]
        )
    for i, omega in enumerate(freqs):
        if viscous:
            laws = complex_laws(problem.table.matrices, viscous, omega, dtemp)
            laws = laws * factors[:, None, None]
            fixed = stiffness(laws.real) + 1j * stiffness(laws.imag)
        dynamic = (fixed - omega**2 * inside).tocsc()
        try:
            v = spla.splu(dynamic).solve(omega**2 * pull.astype(dynamic.dtype))
        except RuntimeError:
            raise ValueError(f"{what}: {omega:g} rad per unit time is a resonance of the "
                             "inclusions: shift the frequency") from None  # fmt: skip
        density[i] = (total * np.eye(3) + pull.T @ v) / volume
    result.frequencies = freqs
    result.density = density.real if lossless else density
    return result
