"""The tortuosity factor of the pores of a voxel image, between two of its faces.

A species diffuses through the phases of an image, each with its diffusivity relative to
that of the free medium, ``D0 = 1`` (the electrolyte that fills the pores of a battery
electrode; zero: a phase that it cannot cross). With the concentration held at 1 on one
face of the image and at 0 on the opposite face, and no flux through the four other
faces, the steady flux ``J`` through the image gives its effective diffusivity along
the axis normal to these faces,

    D_eff / D0 = J L / (A dC),

``L`` the length of the image along the axis and ``A`` its section, and three numbers
that the literature uses for it (Usseglio-Viretta et al. 2018, eqs. 1 to 3): the
MacMullin number ``N_M = D0 / D_eff`` (the formation factor of the rocks), the
tortuosity factor ``tau = eps N_M`` with ``eps`` the porosity, and the exponent ``p`` of
Bruggeman's relation ``D_eff = eps^p D0``, ``tau = eps^(1 - p)``. The same numbers hold
for the ionic conductivity of the electrolyte in the pores.

**Method.** Finite volumes on the voxels: the concentration is constant over each voxel,
two voxels that share a face exchange the flux ``D_ij (c_i - c_j) a / h``, ``D_ij`` the
harmonic mean of their diffusivities (zero if either is zero) — voxels that share only an
edge or a corner exchange nothing —, and the fixed concentrations hold on the outer faces
of the first and last layers, half a voxel from their centres. These are the scheme and
the conditions of TauFactor (Cooper et al. 2016), the code with which Usseglio-Viretta et
al. computed the tortuosity factors of their electrodes; trilinear voxels (the FFT solver
of :mod:`morphogen.homogenization.fft`, periodic) let the flux through the edges and the
corners that pores share, and give lower tortuosity factors on pores a voxel or two wide.
The voxels that conduct but are not joined by faces to both faces of an axis (closed pores,
and dead ends that meet one face only) carry no flux along it and are left out of its
problem. The symmetric system is solved
by conjugate gradients preconditioned by smoothed aggregation
(:class:`~morphogen.homogenization.amg.SmoothedAggregation`, with Gershgorin's bound of
the spectral radius), a hierarchy for each axis (that of the faces of every axis held
preconditions those of single axes poorly: 70 iterations for 11). The flux is read from
the energy of the discrete field,
``W = sum g (c_i - c_j)^2`` over the faces of the voxels and of the image, equal to
``J dC`` at the solution and above it by the energy norm of the error of an iterate: its
relative error is of the order of the square of the residual of the iterations.

:func:`bruggeman_fit` fits the relation of Bruggeman, or its generalization ``tau =
gamma eps^(1 - alpha)`` (Archie's law with a prefactor), to tortuosity factors measured
at several porosities.

References: D. A. G. Bruggeman, Ann. Phys. 416 (1935) 636; E. A. MacMullin, G. A.
Muccini, AIChE J. 2 (1956) 393; S. J. Cooper, A. Bertei, P. R. Shearing, J. A. Kilner,
N. P. Brandon, SoftwareX 5 (2016) 203; F. L. E. Usseglio-Viretta et al., J.
Electrochem. Soc. 165 (2018) A3403.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from morphogen.image import VoxelImage


@dataclass(frozen=True)
class Tortuosity:
    """The effective diffusivity of an image along its axes (:func:`tortuosity_factor`).

    ``porosity`` is the ``eps`` of the tortuosity factors; ``diffusivity`` maps each axis
    solved to ``D_eff / D0``; ``connected`` to the volume fraction of the voxels that
    conduct and are joined by faces to the two faces of the image along it (the porosity
    that percolates); ``iterations`` and ``residual`` those of the conjugate gradients of
    each axis, ``balance`` the relative difference of the fluxes in and out of the image (a
    check of the iterate)."""

    porosity: float
    diffusivity: dict[int, float]
    connected: dict[int, float]
    iterations: dict[int, int] = field(default_factory=dict)
    residual: dict[int, float] = field(default_factory=dict)
    balance: dict[int, float] = field(default_factory=dict)

    @property
    def macmullin(self) -> dict[int, float]:
        """The MacMullin number ``D0 / D_eff`` along each axis (inf: no path)."""
        return {a: 1.0 / d if d > 0.0 else float("inf") for a, d in self.diffusivity.items()}

    @property
    def tortuosity(self) -> dict[int, float]:
        """The tortuosity factor ``eps D0 / D_eff`` along each axis (inf: no path)."""
        return {a: self.porosity * n if np.isfinite(n) else n for a, n in self.macmullin.items()}

    def bruggeman(self, axis: int) -> float:
        """The exponent ``p`` of Bruggeman's relation ``D_eff = eps^p D0`` along an axis."""
        return float(np.log(self.diffusivity[axis]) / np.log(self.porosity))

    def anisotropy(self, axis: int = 2) -> float:
        """The tortuosity factor along ``axis`` over the mean of those along the two others
        (both must have been solved): the anisotropy of Usseglio-Viretta et al. (2018), the
        through-plane factor over the mean in-plane one, with ``axis`` the normal to the
        plane of an electrode."""
        others = [a for a in (0, 1, 2) if a != axis]
        tau = self.tortuosity
        return float(tau[axis] / np.mean([tau[a] for a in others]))

    def to_dict(self) -> dict:
        return {
            "porosity": self.porosity,
            "connected": self.connected,
            "diffusivity": dict(self.diffusivity),
            "macmullin": self.macmullin,
            "tortuosity": self.tortuosity,
            "iterations": dict(self.iterations),
            "residual": dict(self.residual),
            "balance": dict(self.balance),
        }


def _faces(shape, axis: int, end: int) -> tuple:
    index = [slice(None)] * 3
    index[axis] = 0 if end == 0 else shape[axis] - 1
    return tuple(index)


def tortuosity_factor(
    image: VoxelImage,
    diffusivities: dict,
    *,
    axes=(0, 1, 2),
    porosity: float | None = None,
    tol: float = 1e-4,
    maxiter: int = 1000,
) -> Tortuosity:
    """The effective diffusivity, MacMullin number and tortuosity factor of a voxel image
    along each axis of ``axes``, between its two faces normal to the axis, with no flux
    through the others (see the module: the scheme and conditions of TauFactor).

    ``diffusivities`` maps the phases of the image (the values of its voxels) to their
    diffusivities relative to the free medium (0, or a phase left out: impermeable).
    ``porosity`` is the ``eps`` of the tortuosity factors ``eps D0 / D_eff``: by default the
    volume fraction of the voxels that conduct, the pores; give it when a phase of lower
    diffusivity also conducts and the factor is wanted for the pores alone (the carbon and
    binder of an electrode, nanoporous). The voxels may be boxes: the conductances take
    their edges. ``tol``: the residual of the conjugate gradients relative to the flux
    imposed (the flux read from the energy is then exact to about its square)."""
    from scipy import ndimage

    from morphogen.homogenization.amg import SmoothedAggregation, product
    from morphogen.homogenization.solvers import conjugate_gradient

    axes = tuple(int(a) for a in axes)
    if not axes or any(a not in (0, 1, 2) for a in axes) or len(set(axes)) != len(axes):
        raise ValueError(f"axes: distinct among 0, 1, 2, got {axes!r}")
    data = np.asarray(image.data)
    values = {}
    for phase, d in dict(diffusivities).items():
        d = float(d)
        if not (np.isfinite(d) and d >= 0.0):
            raise ValueError(f"diffusivities: finite and not negative, got {d!r} for {phase!r}")
        values[phase] = d
    diffusivity = np.zeros(data.shape)
    for phase, d in values.items():
        if d > 0.0:
            diffusivity[data == phase] = d
    conducting = diffusivity > 0.0
    eps = float(conducting.mean()) if porosity is None else float(porosity)
    if not 0.0 <= eps <= 1.0 or (porosity is not None and eps == 0.0):
        raise ValueError(f"porosity: in (0, 1], got {eps!r}")
    h = np.asarray(image.spacing, dtype=float)
    shape = data.shape
    # the clusters of conducting voxels joined by their faces; those that join the two faces
    # of an axis carry its flux, the others are dead ends (at the concentration of the face
    # that they meet) or closed
    labels, count = ndimage.label(conducting)
    spans = {}
    for a in axes:
        meet = [np.zeros(count + 1, dtype=bool) for _ in (0, 1)]
        for end in (0, 1):
            meet[end][labels[_faces(shape, a, end)]] = True
        spans[a] = meet[0] & meet[1]
        spans[a][0] = False
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    connected = {a: float(sizes[spans[a]].sum() / data.size) for a in axes}
    kept = np.logical_or.reduce([spans[a] for a in axes])[labels]
    n = int(kept.sum())
    if n == 0:
        return Tortuosity(eps, {a: 0.0 for a in axes}, connected)
    index = np.full(shape, -1, dtype=np.int64)
    index[kept] = np.arange(n)
    kept_labels = labels[kept]
    del labels
    # the conductances between neighbours: harmonic means of the diffusivities, a / h
    rows, cols, vals = [], [], []
    diagonal = np.zeros(n)
    for a in range(3):
        if shape[a] < 2:
            continue
        area = np.prod(np.delete(h, a)) / h[a]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        i, j = index[tuple(lo)], index[tuple(hi)]
        both = (i >= 0) & (j >= 0)
        i, j = i[both], j[both]
        di, dj = diffusivity[tuple(lo)][both], diffusivity[tuple(hi)][both]
        g = area * 2.0 * di * dj / (di + dj)
        rows.append(i)
        cols.append(j)
        vals.append(-g)
        diagonal += np.bincount(i, g, minlength=n) + np.bincount(j, g, minlength=n)
    off = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    links = (off + off.T).tocsr()
    del off, rows, cols, vals
    out, iterations, residuals, balance = {}, {}, {}, {}
    for a in axes:
        active = spans[a][kept_labels]
        if not active.any():
            out[a], iterations[a], residuals[a], balance[a] = 0.0, 0, 0.0, 0.0
            continue
        # the conductances of the voxels of the two faces to the faces, half a voxel away
        area = np.prod(np.delete(h, a)) / h[a]
        held = []
        for end in (0, 1):
            face = _faces(shape, a, end)
            k = index[face]
            on = k >= 0
            k, d = k[on], diffusivity[face][on]
            on = active[k]
            held.append((k[on], area * 2.0 * d[on]))
        (k_in, g_in), (k_out, g_out) = held
        own = np.bincount(k_in, g_in, minlength=n) + np.bincount(k_out, g_out, minlength=n)
        # the clusters that span another axis only carry no flux along this one: a unit
        # diagonal keeps their rows regular, their concentrations zero
        rest = np.where(active, 0.0, 1.0)
        matrix = (links + sp.diags(diagonal + own + rest)).tocsr()
        cycle = SmoothedAggregation(matrix, radius="bound")
        rhs = np.bincount(k_in, g_in, minlength=n)  # the concentration 1 on the first face
        x, its, res = conjugate_gradient(lambda p, m=matrix: product(m, p), cycle, rhs, tol,
                                         maxiter)  # fmt: skip
        x[~active] = 0.0
        energy = float(x @ product(matrix, x) - 2.0 * rhs @ x + g_in.sum())
        flux_in = float(np.sum(g_in * (1.0 - x[k_in])))
        flux_out = float(np.sum(g_out * x[k_out]))
        section = float(np.prod(np.delete(h * np.asarray(shape), a)))
        out[a] = float(max(energy, 0.0) * shape[a] * h[a] / section)
        iterations[a] = int(its)
        residuals[a] = float(res)
        balance[a] = abs(flux_in - flux_out) / max(abs(flux_in), abs(flux_out), 1e-300)
    return Tortuosity(eps, out, connected, iterations, residuals, balance)


def bruggeman_fit(porosity, tortuosity, *, prefactor: bool = True) -> dict:
    """Bruggeman's relation fitted to tortuosity factors measured at several porosities,
    by least squares on their logarithms: ``tau = gamma eps^(1 - alpha)`` (Archie's law with
    a prefactor, Usseglio-Viretta et al. 2018, eq. 3) or, with ``prefactor=False``,
    ``tau = eps^(1 - p)`` (Bruggeman, ``gamma = 1``). Returns ``gamma``, ``alpha`` (``p``
    when ``gamma`` is 1) and the root mean square of the relative misfit ``rms``."""
    eps = np.asarray(porosity, dtype=float).ravel()
    tau = np.asarray(tortuosity, dtype=float).ravel()
    if eps.shape != tau.shape or eps.size < (2 if prefactor else 1):
        raise ValueError("porosity, tortuosity: as many of each, two at least with a prefactor")
    if np.any((eps <= 0.0) | (eps >= 1.0)) or np.any(tau <= 0.0):
        raise ValueError("porosity in (0, 1) and tortuosity positive")
    x, y = np.log(eps), np.log(tau)
    if prefactor:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = float(x @ y / (x @ x)), 0.0
    gamma, alpha = float(np.exp(intercept)), float(1.0 - slope)
    fitted = gamma * eps ** (1.0 - alpha)
    rms = float(np.sqrt(np.mean((fitted / tau - 1.0) ** 2)))
    return {"gamma": gamma, "alpha": alpha, "rms": rms}


__all__ = ["Tortuosity", "bruggeman_fit", "tortuosity_factor"]
