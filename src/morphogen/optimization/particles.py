"""Designs of particles: the topology optimization of a periodic cell whose design
variables are the particles of a sphere assembly, each kept or removed whole.

The ground set is a realization of a model of particles (Boolean or Cox spheres, packings:
any morphology of spheres in a periodic box). Every particle ``i`` has a presence
``x_i`` in [0, 1], projected by a Heaviside function with continuation,
``y_i = H_beta(x_i)``, and the density of voxel ``e`` is the probability that it is
covered by the particles present,

    rho_e = 1 - prod_i (1 - a_ie y_i),

``a_ie`` the fraction of the voxel inside particle ``i`` (sub-sampled, periodic images
included): the coverage of the union of the particles kept when the presences are 0 or 1.
The voxels conduct or stiffen as in :class:`~morphogen.optimization.topology.CellOptimization`,
``eps + (1 - eps) rho_e^p`` times the material of the particles (the matrix at
``eps``), and

    d rho_e / d y_i = a_ie prod_{j != i} (1 - a_je y_j)

carries the derivatives of the objective and of the volume to the presences (method of
moving asymptotes). The design is the particles of presence above 1/2: a subset of the
ground set, every particle whole, the same rule giving its tensor (the voxels partly
covered conduct as the ``p``-th power of their coverage, which comes closer to the
tensors of finer grids than their threshold at 1/2).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import heaviside, heaviside_derivative
from morphogen.optimization.mma import MMA
from morphogen.optimization.topology import CellDesign, CellOptimization

#: Starts of a design of particles: all of them, a uniform presence (the volume fraction
#: over that of all the particles), or presences at random around it
PARTICLE_INITIAL = ("all", "uniform", "random")


@dataclass
class Coverage:
    """The fractions of the voxels of a cell inside its particles, a sparse matrix in
    coordinates: voxel ``rows`` (flat index), particle ``cols``, fraction ``values``."""

    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    n_voxels: int
    n_particles: int

    def union(self, presence) -> tuple[np.ndarray, np.ndarray]:
        """The densities of the voxels for the presences of the particles,
        ``rho_e = 1 - prod_i (1 - a_ie y_i)``, and for each entry ``(e, i)`` the product
        of the other factors of its voxel, ``prod_{j != i} (1 - a_je y_j)`` (the voxels
        covered whole by a particle present have a zero factor: counted apart)."""
        y = np.asarray(presence, dtype=float)
        f = 1.0 - self.values * y[self.cols]
        zero = f <= 1e-12
        safe = np.where(zero, 1.0, f)
        log = np.bincount(self.rows, weights=np.log(safe), minlength=self.n_voxels)
        zeros = np.bincount(self.rows, weights=zero.astype(float), minlength=self.n_voxels)
        rest = np.exp(log)  # the product of the non-zero factors of each voxel
        density = 1.0 - np.where(zeros == 0, rest, 0.0)
        z, r = zeros[self.rows], rest[self.rows]
        other = np.where(z == 0, r / safe, np.where((z == 1) & zero, r, 0.0))
        return density, other

    def transpose(self, g, other) -> np.ndarray:
        """The derivatives with respect to the presences of a function of the densities,
        from its derivatives ``g`` with respect to the densities (``other``: from
        :meth:`union` at the same presences)."""
        g = np.asarray(g, dtype=float).ravel()
        weights = g[self.rows] * self.values * other
        return np.bincount(self.cols, weights=weights, minlength=self.n_particles)

    def per_particle(self) -> np.ndarray:
        """The volume of each particle in voxels (its periodic images included)."""
        return np.bincount(self.cols, weights=self.values, minlength=self.n_particles)


def _spheres_of(particles):
    """The spheres of a morphology of spheres, or the spheres themselves."""
    from morphogen.primitives import Spheres

    if isinstance(particles, Spheres):
        return particles
    spheres = getattr(particles, "spheres", None)
    segments = getattr(particles, "segments", None)
    if not isinstance(spheres, Spheres) or not len(spheres):
        raise ValueError(
            "particles: spheres, or a morphology of spheres (Boolean or Cox spheres, a packing)"
        )
    if segments is not None and len(segments):
        raise ValueError("particles: a morphology of spheres alone (no fibres nor struts)")
    return spheres


def particle_coverage(particles, domain, shape, *, supersampling: int = 4) -> Coverage:
    """The fraction of each voxel of the grid ``shape`` on the periodic ``domain`` inside
    each particle (``supersampling**3`` samples a voxel; the periodic images of the
    particles included): the sparse matrix of a design of particles."""
    spheres = _spheres_of(particles)
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("shape: three positive numbers of voxels")
    ss = int(supersampling)
    if not 1 <= ss <= 8:
        raise ValueError("supersampling: an integer between 1 and 8")
    lower = np.asarray(domain.lower, dtype=float)
    h = np.asarray(domain.lengths, dtype=float) / np.asarray(shape)
    sub = (np.arange(ss) + 0.5) / ss
    rows, cols, vals = [], [], []
    centers = spheres.centers - lower
    for i, (center, radius) in enumerate(zip(centers, spheres.radii, strict=True)):
        first = np.floor((center - radius) / h).astype(int)
        last = np.floor((center + radius) / h).astype(int)
        index, d2 = [], []
        for a in range(3):
            idx = np.arange(first[a], last[a] + 1)
            index.append(idx % shape[a])
            d2.append(((idx[:, None] + sub[None, :]) * h[a] - center[a]) ** 2)
        step = max(1, int(4e6 // (len(index[1]) * len(index[2]) * ss**3)))  # slabs along x
        inside = (
            np.concatenate(
                [
                    (
                        d2[0][start : start + step, None, None, :, None, None]
                        + d2[1][None, :, None, None, :, None]
                        + d2[2][None, None, :, None, None, :]
                        <= radius * radius
                    ).sum(axis=(3, 4, 5))
                    for start in range(0, len(index[0]), step)
                ]
            )
            / ss**3
        )
        ix, iy, iz = np.nonzero(inside)
        rows.append((index[0][ix] * shape[1] + index[1][iy]) * shape[2] + index[2][iz])
        cols.append(np.full(len(ix), i))
        vals.append(inside[ix, iy, iz])
    rows = np.concatenate(rows) if rows else np.empty(0, dtype=int)
    cols = np.concatenate(cols) if cols else np.empty(0, dtype=int)
    vals = np.concatenate(vals) if vals else np.empty(0)
    n = len(spheres)
    # a particle wider than the cell covers some voxels through several of its images
    key = rows.astype(np.int64) * max(n, 1) + cols
    order = np.argsort(key, kind="stable")
    key, rows, cols, vals = key[order], rows[order], cols[order], vals[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.empty(0, int)
    values = np.minimum(np.add.reduceat(vals, starts), 1.0) if len(key) else vals
    return Coverage(rows[starts], cols[starts], values, int(np.prod(shape)), n)


@dataclass
class ParticleDesign(CellDesign):
    """The result of a design of particles: those kept (``kept``, a mask of the ground
    set ``particles``) and, as for :class:`CellDesign`, the densities of the voxels (the
    coverage of the particles kept), the presences (``design``) and the tensors: of the
    last iteration (``tensor``) and of the particles kept, every one whole
    (``binary_tensor``, with the rule of the optimization)."""

    particles: object = None
    kept: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    domain: object = None

    @property
    def spheres(self):
        """The particles kept: the spheres of the design."""
        return self.particles.subset(self.kept)

    def refined_properties(self, factor: int = 2, *, tol: float = 1e-6) -> dict[str, float]:
        """Engineering constants of the particles kept on a grid ``factor`` times finer,
        with the rule of the optimization (the voxels conduct or stiffen as the ``p``-th
        power of their coverage, the matrix at the floor): constants that drop on
        refinement call for a finer grid (contacts of the particles too thin for it)."""
        from morphogen.homogenization.materials import Material
        from morphogen.optimization.topology import THERMAL, tensor_properties

        f = int(factor)
        if f < 1:
            raise ValueError("factor: a positive integer")
        shape = tuple(n * f for n in self.density.shape)
        cover = self.to_microstructure().voxelize(
            shape=shape, supersampling=int(self.settings.get("supersampling", 4))
        )
        eps = float(self.settings.get("stiffness_floor", 1e-3))
        p = float(self.settings.get("penalty", 3.0))
        material = self.settings.get(
            "material", {"young": 1.0, "poisson": 0.3, "conductivity": 1.0}
        )
        cell = PeriodicCell(
            shape,
            (float(self.settings.get("voxel_size", 1.0)) / f,) * 3,
            physics="thermal" if self.settings.get("objective") in THERMAL else "elastic",
            material=Material.from_config(material),
            tol=tol,
        )
        fraction = np.asarray(cover.data, dtype=float)
        tensor, _ = cell.solve(eps + (1.0 - eps) * fraction**p)
        return tensor_properties(tensor, planar=False)

    def to_microstructure(self, domain=None, *, smoothing: float = 0.0):
        """The design as a morphology of spheres: the particles kept, whole, in the box
        of the ground set (phase 1 the particles, phase 0 the matrix); ``smoothing`` has
        nothing to smooth."""
        from morphogen.models.union import PrimitiveUnion

        return PrimitiveUnion(
            self.domain if domain is None else domain,
            spheres=self.spheres,
            metadata={"optimization": dict(self.settings)},
        )


class ParticleOptimization(CellOptimization):
    """The optimization of a periodic cell whose design variables are the particles of
    a sphere assembly, each kept or removed whole (see the module).

    ``particles`` are spheres, or a morphology of spheres, of the periodic ``domain`` (the
    cell), cut into ``shape`` voxels (cubic, a cell in space); ``volume_fraction`` bounds
    the volume of the particles kept (default: that of them all, no bound). The other
    settings are those of :class:`CellOptimization`, with the method MMA, no symmetry
    (that of a random set is none) and a projection of the presences (``projection``,
    its final sharpness). ``initial``: ``all`` the particles (the morphology as it is),
    a ``uniform`` presence, ``random`` presences, or the presences given."""

    def __init__(
        self,
        particles,
        domain,
        shape,
        volume_fraction: float | None = None,
        *,
        projection: float = 32.0,
        initial="all",
        supersampling: int = 4,
        **kwargs,
    ):
        spheres = _spheres_of(particles)
        shape = tuple(int(n) for n in shape)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape: three positive numbers of voxels")
        if shape[2] == 1:
            raise ValueError("particles: a cell in space (nz > 1), as the particles are spheres")
        if not getattr(domain, "periodic", False):
            raise ValueError("particles: those of a periodic domain (the cell repeats)")
        if len(spheres) < 2:
            raise ValueError("particles: at least two")
        spacing = np.asarray(domain.lengths, dtype=float) / np.asarray(shape)
        if np.ptp(spacing) > 1e-6 * spacing.max():
            raise ValueError(
                "shape: cubic voxels, the numbers of voxels in the ratios of the sides of the "
                f"domain {tuple(float(v) for v in domain.lengths)}"
            )
        for key, allowed in (("method", "mma"), ("symmetry", "none")):
            if kwargs.get(key, allowed) != allowed:
                raise ValueError(
                    f"{key}: a design of particles takes {allowed!r} (method of moving "
                    "asymptotes; a random set of particles has no symmetry)"
                )
        kwargs.update(method="mma", symmetry="none")
        kwargs.pop("filter_radius", None)  # the particles are their own scale
        kwargs.pop("voxel_size", None)  # that of the domain and the grid
        self.particles = spheres
        self.domain = domain
        self.supersampling = int(supersampling)
        self.coverage = particle_coverage(spheres, domain, shape, supersampling=supersampling)
        self.full_fraction = float(self.coverage.union(np.ones(len(spheres)))[0].mean())
        if volume_fraction is None:
            volume_fraction = min(self.full_fraction, 1.0 - 1e-9)
        if isinstance(initial, str):
            if initial not in PARTICLE_INITIAL:
                raise ValueError(
                    f"initial: one of {PARTICLE_INITIAL}, or presences of the particles"
                )
        else:
            initial = np.asarray(initial, dtype=float)
            if initial.shape != (len(spheres),):
                raise ValueError(f"initial: the presences of the {len(spheres)} particles")
            if not np.all(np.isfinite(initial)) or initial.min() < 0 or initial.max() > 1:
                raise ValueError("initial: presences in [0, 1]")
        super().__init__(
            shape,
            volume_fraction,
            voxel_size=float(spacing[0]),
            projection=projection,
            initial="uniform",
            **kwargs,
        )
        self.initial = initial
        radius = float(np.median(spheres.radii)) / float(spacing[0])
        if radius < 2.0:
            warnings.warn(
                f"particles: a median radius of {radius:.1f} voxels; a finer grid (3 voxels "
                "or more) resolves the contacts of the particles, which carry the flux",
                stacklevel=2,
            )
        self.start_tensor = None
        if self.objective == "target_conductivity":
            self._check_start()

    def _check_start(self) -> None:
        """Tell the target conductivities along the axes above those of all the particles:
        the homogenized tensor grows with the conductivity of every voxel, so removing
        particles only lowers it, and no subset of them reaches such a target."""
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics="thermal",
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        density = self.coverage.union(np.ones(len(self.particles)))[0].reshape(self.shape)
        self.start_tensor, _ = cell.solve(self.eps + (1.0 - self.eps) * density**self.penalty)
        target, start = np.diag(self.target), np.diag(self.start_tensor)[:3]
        above = [
            f"{'xyz'[i]}: {target[i]:.3g} > {start[i]:.3g}"
            for i in range(3)
            if np.isfinite(target[i]) and target[i] > start[i] * (1 + 1e-6)
        ]
        if above:
            warnings.warn(
                "target: conductivities above those of all the particles ("
                + ", ".join(above)
                + "): removing particles only lowers them, and the design comes as close as "
                "it can",
                stacklevel=3,
            )

    def settings(self) -> dict:
        out = super().settings()
        out.pop("filter_radius", None)
        out.update(
            design="particles",
            particles=len(self.particles),
            supersampling=self.supersampling,
            initial=self.initial if isinstance(self.initial, str) else "given",
        )
        return out

    def initial_presence(self, rng: np.random.Generator) -> np.ndarray:
        """The presences of the start: 1 (``all``), the volume fraction over that of all
        the particles (``uniform``), noise about it (``random``), or those given."""
        n = len(self.particles)
        if not isinstance(self.initial, str):
            return np.array(self.initial, dtype=float)
        if self.initial == "all":
            return np.ones(n)
        v = min(1.0, self.volume_fraction / max(self.full_fraction, 1e-12))
        if self.initial == "uniform":
            return np.full(n, v)
        return np.clip(v + 0.25 * min(v, 1 - v) * (2 * rng.random(n) - 1), 0.0, 1.0)

    def run(self, rng: np.random.Generator | None = None, callback=None) -> ParticleDesign:
        """Optimize the presences; ``callback(iteration, density, objective)`` is called
        every iteration and stops the optimization there when it returns True (the
        particles of presence above 1/2 so far)."""
        rng = np.random.default_rng() if rng is None else rng
        t0 = time.perf_counter()
        cov = self.coverage
        n = cov.n_voxels
        cell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            cases=self.cases,
            tol=self.solver_tol,
        )
        p, eps = self.penalty, self.eps
        beta = 1.0 if self.projection > 0 else 0.0
        x = self.initial_presence(rng)
        n_cons = 2 if (self.objective == "poisson_ratio" and self.min_stiffness > 0) else 1
        mma = MMA(len(x), n_cons, 0.0, 1.0, move=self.move)
        hist = {
            "iteration": [],
            "objective": [],
            "volume": [],
            "change": [],
            "beta": [],
            "solver_iterations": [],
            "kept": [],
        }
        scale0 = None
        converged = False
        it = 0
        tensor = np.full((6, 6), np.nan)
        value = np.nan
        for it in range(1, self.iterations + 1):
            y = heaviside(x, beta) if beta > 0 else x
            density, other = cov.union(y)
            density = density.reshape(self.shape)
            s = eps + (1.0 - eps) * density**p
            ds = (1.0 - eps) * p * np.maximum(density, 1e-12) ** (p - 1)
            before = cell.iterations
            tensor, energies = cell.solve(s)
            value, grad_s, extra = self.objective_value(tensor, cell, energies, it)
            dy = heaviside_derivative(x, beta)

            def to_design(g, factor=ds, other=other, dy=dy):
                """Derivatives with respect to the presences (chain rule through the
                interpolation, the union of the particles and their projection)."""
                return cov.transpose(np.asarray(g).reshape(self.shape) * factor, other) * dy

            g_x = to_design(grad_s)
            g_v = to_design(np.full(self.shape, 1.0 / n), 1.0)
            volume = float(density.mean())
            if scale0 is None:
                scale0 = 10.0 / max(abs(value), 1e-12)
            cons = [volume / self.volume_fraction - 1.0] + [c for c, _ in extra]
            grads = [g_v / self.volume_fraction] + [to_design(g) for _, g in extra]
            x_new = mma.update(x, scale0 * value, scale0 * g_x, cons, np.array(grads))
            x_new = np.clip(x_new, 0.0, 1.0)
            change = float(np.max(np.abs(x_new - x)))
            x = x_new
            hist["iteration"].append(it)
            hist["objective"].append(float(value))
            hist["volume"].append(volume)
            hist["change"].append(change)
            hist["beta"].append(beta)
            hist["solver_iterations"].append(cell.iterations - before)
            hist["kept"].append(int(np.count_nonzero(x > 0.5)))
            if callback is not None and callback(it, density, value) is True:
                break  # stopped by the caller: the particles kept so far
            done = change < self.tolerance
            sharp = beta == 0.0 or beta >= self.projection
            if done and sharp:
                converged = True
                break
            if beta > 0 and not sharp and (done or it % 40 == 0):
                beta = min(2.0 * beta, self.projection)
                mma.reset()
        kept = x > 0.5  # the presences projected above 1/2
        density = cov.union(kept.astype(float))[0].reshape(self.shape)
        # the particles kept, every one whole, with the rule of the optimization
        dcell = PeriodicCell(
            self.shape,
            (self.voxel_size,) * 3,
            physics=self.physics,
            material=self.material,
            tol=1e-6,
        )
        design_tensor, _ = dcell.solve(eps + (1.0 - eps) * density**p)
        return ParticleDesign(
            density=density,
            design=x,
            tensor=tensor,
            binary_tensor=design_tensor,
            objective=float(value),
            volume_fraction=float(density.mean()),
            binary_fraction=float(np.mean(density > 0.5)),
            iterations=it,
            converged=converged,
            history=hist,
            settings=self.settings(),
            time_s=time.perf_counter() - t0,
            particles=self.particles,
            kept=kept,
            domain=self.domain,
        )
