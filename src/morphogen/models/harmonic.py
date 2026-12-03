"""Harmonic structures: a continuous network of fine grains around islands of coarse grains, the
bimodal and ordered grain sizes of metals sintered from powders whose particles were milled at
their surface (Ameyama and coworkers: the "harmonic structure design", Fujiwara & Ameyama 2015;
Vajpai et al. 2016).

The powder particles are the cells of a Laguerre tessellation of packed spheres (§4): their
equivalent diameters follow a law, as the particles of a powder. Milling deforms the surface
of each particle, which recrystallizes into fine grains when it is sintered, while its core
keeps coarse ones: the **shell** of a particle is the part of its cell within ``t``
(``shell_thickness``) of its boundary, the **core** the rest. Joined across the boundaries of
the particles, the shells form a network of fine grains that runs through the whole material
and holds the cores as islands.

The fine grains are the Voronoi cells of germs uniform in the shells, of the intensity of
the grains of equivalent diameter ``d_f`` (``fine_grain_size``: one germ per ``π d_f³ / 6``),
and the coarse grains those of germs uniform in the cores, of ``d_c`` (``coarse_grain_size``),
each core divided among its own germs only (the nearest germ of the same particle; a particle
without a germ of its core is a single grain, of its germ). Each grain has a crystal
orientation, uniform or of a ``texture``. The phases: 1 the cores (coarse grains), 2 the shells
(fine grains); the labels: the coarse grains, then the fine ones.

A ``shell_fraction`` gives the thickness ``t`` that makes the shells that fraction of the
realization (by the distances of 200 000 random points to the boundaries of their particles,
whose quantile it is). To first order in ``t`` the shells are ``2 t S_V`` of the volume, ``S_V``
the area of the boundaries of the particles per unit volume (``summary``: measured on the
realization); for spherical particles of diameters ``D`` the fraction would be
``1 - E[(D - 2t)³] / E[D³]`` (the theory), the polyhedra of the tessellation having a little
more surface than their spheres.

The implicit functions of the two phases are the distance of each point to the boundary of its
particle less ``t`` (exact: the cells are convex), of either sign; the grains are labels of the
points, which the exact meshes give each element by its centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Constant, Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.grains import nearest_of_parent, periodic_tree, query_points
from morphogen.models.tessellation import Laguerre, Tessellation
from morphogen.orientations import (
    OrientationDistribution,
    fibre_orientations,
    random_orientations,
)
from morphogen.seeding import SeedLike, make_rng

#: Points processed at once
_CHUNK = 1 << 20
#: Random points of the realization by which a shell fraction is solved and measured
_SAMPLES = 200_000


@register_kind
class HarmonicStructure(Microstructure):
    """The particles of a powder (a tessellation) with shells of fine grains and cores of
    coarse ones (see :mod:`morphogen.models.harmonic`)."""

    kind = "harmonic"
    has_labels = True
    lipschitz = 1.0

    def __init__(self, domain: Domain, particles: Tessellation, shell: float, coarse,
                 coarse_particle, fine, orientations=None, **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.particles = particles
        self.shell = float(shell)
        self.coarse = np.asarray(coarse, dtype=float).reshape(-1, 3)
        self.coarse_particle = np.asarray(coarse_particle, dtype=np.int64).reshape(-1)
        self.fine = np.asarray(fine, dtype=float).reshape(-1, 3)
        n = len(self.coarse) + len(self.fine)
        self._orientations = (None if orientations is None
                              else np.asarray(orientations, dtype=float).reshape(n, 3))  # fmt: skip
        lower, lengths = domain.lower, domain.lengths
        periodic = bool(domain.periodic)
        self._coarse_tree = periodic_tree(self.coarse, lower, lengths, periodic)[0]
        self._fine_tree = periodic_tree(self.fine, lower, lengths, periodic)[0] if len(self.fine) \
            else None  # fmt: skip

    @property
    def n_coarse(self) -> int:
        return len(self.coarse)

    @property
    def n_fine(self) -> int:
        return len(self.fine)

    @property
    def n_grains(self) -> int:
        return self.n_coarse + self.n_fine

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of each grain: 1 the coarse grains of the cores, 2 the fine ones."""
        return np.concatenate([np.ones(self.n_coarse), np.full(self.n_fine, 2)]).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray | None:
        """The crystal orientations of the grains (Bunge angles, degrees)."""
        return self._orientations

    def implicit_phases(self) -> list[int]:
        return [1, 2]

    # -- points ---------------------------------------------------------------------------

    def _where(self, points):
        """The particle of each point and its distance to the boundary of that particle
        (exact up to the shell thickness and beyond it by at least that)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        particle = self.particles.cell_of(pts)
        depth = self.particles.boundary_distance(pts, 2.0 * self.shell)
        return pts, particle, depth

    def label_of(self, points) -> np.ndarray:
        """The grain of each point: in a shell, the nearest fine germ; in a core, the nearest
        coarse germ of its particle."""
        pts, particle, depth = self._where(points)
        out = np.empty(len(pts), dtype=np.int64)
        lower, lengths = self.domain.lower, self.domain.lengths
        periodic = bool(self.domain.periodic)
        q = query_points(pts, lower, lengths, periodic)
        shell = depth < self.shell
        if np.any(shell) and self._fine_tree is not None:
            out[shell] = self.n_coarse + self._fine_tree.query(q[shell])[1]
        elif np.any(shell):  # no fine germ at all: the coarse grains reach the boundaries
            shell[:] = False
        core = ~shell
        if np.any(core):
            found = nearest_of_parent(self._coarse_tree, self.coarse_particle, q[core],
                                      particle[core])  # fmt: skip
            lost = found < 0  # (a particle without germs: the nearest coarse germ)
            if np.any(lost):
                found[lost] = self._coarse_tree.query(q[core][lost])[1]
            out[core] = found
        return out

    def phase_at(self, points) -> np.ndarray:
        """The phase of each point: 1 in a core, 2 in a shell."""
        _, _, depth = self._where(points)
        return np.where(depth < self.shell, 2, 1).astype(np.uint8)

    def contains(self, points) -> np.ndarray:
        return self.phase_at(points) == 1

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The function of the shells, the distance to the boundary of the particle less the
        shell thickness, and its opposite for the cores, clipped to ``[-reach, reach]``."""
        reach = 2.0 * self.shell if not np.isfinite(reach) else float(reach)
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        depth = self.particles.boundary_distance(pts, self.shell + reach)
        shell = np.clip(depth - self.shell, -reach, reach)
        return {1: -shell, 2: shell}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[1]

    # -- grids ----------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what) -> np.ndarray:
        nx, ny, nz = grid.shape
        out = None
        step = max(1, _CHUNK // (nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            values = what(grid.center_points(k0, k1)).reshape(nx, ny, k1 - k0)
            if out is None:
                out = np.empty(grid.shape, dtype=values.dtype)
            out[:, :, k0:k1] = values
        return out

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, lambda p: self.label_of(p).astype(np.int32))
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, self.phase_at)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._on_grid(fine, self.phase_at) == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None,
                        grid: Grid | None = None) -> VoxelImage:  # fmt: skip
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in (1, 2):
            raise ValueError(f"phase {phase}: the phases of this structure are [1, 2]")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        data = self._on_grid(grid, lambda p: self.phase_level_sets_at(p, band)[phase])
        return VoxelImage.from_grid(data.astype(np.float32), grid, name="level_set",
                                    metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- description ----------------------------------------------------------------------

    def shell_fraction(self, samples: int = _SAMPLES, seed: int = 0) -> float:
        """The fraction of the shells, at random points of the domain."""
        rng = np.random.default_rng(seed)
        pts = self.domain.lower + rng.random((int(samples), 3)) * self.domain.lengths
        return float(np.mean(self.phase_at(pts) == 2))

    def summary(self) -> dict:
        out = {"n_particles": self.particles.n_cells, "n_coarse_grains": self.n_coarse,
               "n_fine_grains": self.n_fine, "shell_thickness": self.shell}  # fmt: skip
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        geo = {"particles": self.particles._geometry(), "shell": self.shell,
               "coarse": self.coarse.tolist(), "coarse_particle": self.coarse_particle.tolist(),
               "fine": self.fine.tolist()}  # fmt: skip
        if self._orientations is not None:
            geo["orientations"] = self._orientations.tolist()
        return geo

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        particles = Tessellation._from_geometry(domain, geometry["particles"],
                                                metadata=(kwargs.get("metadata") or {}).get(
                                                    "particles"))  # fmt: skip
        return cls(domain, particles, geometry["shell"], geometry["coarse"],
                   geometry["coarse_particle"], geometry["fine"], geometry.get("orientations"),
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class Harmonic(Model):
    """Harmonic structures (see :mod:`morphogen.models.harmonic`): the particles of a powder
    (a Laguerre tessellation of packed spheres), each with a shell of fine grains, the shells
    joined into a network around cores of coarse grains."""

    name = "harmonic"
    phases: ClassVar[dict[int, str]] = {1: "coarse grains (cores)", 2: "fine grains (shells)"}
    has_level_set: ClassVar[bool] = False
    count_label = "particles"

    particle_diameter: Distribution = param(
        Constant(1.0),
        doc="The equivalent diameter of the powder particles (a number or a law)",
        kind="distribution",
        unit="length",
    )
    shell_thickness: float | None = param(
        None,
        doc="The thickness of the shell of fine grains of each particle (or shell_fraction)",
        unit="length",
    )
    shell_fraction: float | None = param(
        None, doc="The volume fraction of the shells (or shell_thickness)", kind="fraction"
    )
    fine_grain_size: float = param(0.05, doc="The equivalent diameter of the fine grains",
                                   unit="length")  # fmt: skip
    coarse_grain_size: float = param(
        0.3, doc="The equivalent diameter of the coarse grains", unit="length"
    )
    packing_fraction: float = param(
        0.35,
        doc="The fraction of the packed spheres of the Laguerre germs of the particles",
        kind="fraction",
    )
    crystal_orientations: bool = param(True, doc="A crystal orientation for each grain",
                                       kind="bool")  # fmt: skip
    texture: OrientationDistribution | None = param(
        None,
        doc="The texture of the orientations (a fibre law; default uniform)",
        kind="orientation",
    )

    def _validate(self) -> None:
        if (self.shell_thickness is None) == (self.shell_fraction is None):
            raise ValueError("give exactly one of shell_thickness and shell_fraction")
        if self.shell_thickness is not None:
            check_positive(self.shell_thickness, "shell_thickness")
        if self.shell_fraction is not None:
            check_fraction(self.shell_fraction, "shell_fraction")
        check_positive(self.fine_grain_size, "fine_grain_size")
        check_positive(self.coarse_grain_size, "coarse_grain_size")
        if not 0.0 < self.packing_fraction < 0.6:
            raise ValueError("packing_fraction: between 0 and 0.6")

    def mean_particle_volume(self) -> float:
        return math.pi * self.particle_diameter.moment(3) / 6.0

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / self.mean_particle_volume()

    def _particles(self, domain: Domain, rng) -> Tessellation:
        n = max(1, round(domain.volume / self.mean_particle_volume()))
        model = Laguerre(n_cells=n if domain.periodic else None,
                         intensity=None if domain.periodic else n / domain.volume,
                         radius=self.particle_diameter.scaled(0.5), germs="packing",
                         packing_fraction=self.packing_fraction)  # fmt: skip
        return model.generate(domain, rng)

    def generate(self, domain: Domain, seed: SeedLike = None) -> HarmonicStructure:
        rng, seed_info = make_rng(seed)
        particles = self._particles(domain, rng)
        lower = np.asarray(domain.lower, dtype=float)
        lengths = np.asarray(domain.lengths, dtype=float)
        if self.shell_thickness is not None:
            t = float(self.shell_thickness)
        else:  # the quantile of the distances to the boundaries of the particles
            pts = lower + rng.random((_SAMPLES, 3)) * lengths
            reach = 0.5 * float(np.cbrt(self.mean_particle_volume()))
            depth = particles.boundary_distance(pts, reach)
            t = float(np.quantile(depth, self.shell_fraction))
        # the germs: uniform in the shells (fine) and in the cores (coarse), in the domain
        # and, for a window, a margin of a few grains about it
        margin = 0.0 if domain.periodic else 2.0 * max(self.coarse_grain_size,
                                                       self.fine_grain_size)  # fmt: skip
        box_lower = lower - margin
        box = lengths + 2.0 * margin
        volume = float(np.prod(box))
        fine = self._germs(rng, particles, box_lower, box, volume, self.fine_grain_size, t, True)
        coarse = self._germs(rng, particles, box_lower, box, volume, self.coarse_grain_size, t,
                             False)  # fmt: skip
        owner = particles.cell_of(coarse) if len(coarse) else np.zeros(0, dtype=np.int64)
        missing = np.setdiff1d(np.arange(particles.n_cells), owner)
        if len(missing):  # a particle without germs in its core: one grain, of its germ
            coarse = np.concatenate([coarse, particles.germs[missing]])
            owner = np.concatenate([owner, missing])
        n = len(coarse) + len(fine)
        orientations = None
        if self.crystal_orientations:
            orientations = (fibre_orientations(rng, n, self.texture) if self.texture is not None
                            else random_orientations(rng, n))  # fmt: skip
        out = HarmonicStructure(domain, particles, t, coarse, owner, fine, orientations,
                                model=self, seed=seed_info,
                                metadata={"particles": particles.metadata})  # fmt: skip
        area, _ = particles.cell_complex(whole=False).facet_vectors()
        inside = np.asarray(particles.cell_complex(whole=False).facet_box) == 0
        s_v = float(np.linalg.norm(area[inside], axis=1).sum() / domain.volume)
        out.metadata["summary"] = {"shell_fraction": out.shell_fraction(20_000, 1),
                                   "boundary_surface_density": s_v,
                                   "shell_fraction_first_order": 2.0 * t * s_v}  # fmt: skip
        return out

    @staticmethod
    def _germs(rng, particles, lower, box, volume, size, t, shell: bool) -> np.ndarray:
        """Germs of grains of an equivalent diameter, uniform in the shells or in the cores of
        the particles (rejection of uniform points of the box)."""
        per = math.pi * size**3 / 6.0
        want = volume / per  # the germs over the whole box, kept where they fall right
        n = int(rng.poisson(want))
        if n == 0:
            return np.zeros((0, 3))
        out = []
        for start in range(0, n, _CHUNK):
            k = min(_CHUNK, n - start)
            pts = lower + rng.random((k, 3)) * box
            depth = particles.boundary_distance(pts, 2.0 * t)
            out.append(pts[(depth < t) == shell])
        return np.concatenate(out) if out else np.zeros((0, 3))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The shell fraction of spherical particles of the diameters of the particles,
        ``1 - E[(D - 2t)³] / E[D³]``; the mean volumes of the grains; the number of particles
        per unit volume."""
        out = {"particle_density": 1.0 / self.mean_particle_volume(),
               "fine_grain_volume": math.pi * self.fine_grain_size**3 / 6.0,
               "coarse_grain_volume": math.pi * self.coarse_grain_size**3 / 6.0}  # fmt: skip
        if self.shell_thickness is not None:
            t = self.shell_thickness
            d = self.particle_diameter
            out["shell_fraction_spheres"] = 1.0 - d.expect(
                lambda x: np.clip(x - 2.0 * t, 0.0, None) ** 3
            ) / d.moment(3)
        return out
