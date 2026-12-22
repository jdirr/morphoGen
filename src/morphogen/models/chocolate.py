"""Chocolate: a dense suspension of sugar crystals, cocoa and milk solids in cocoa butter, and the
chocolate bar, a tablet of squares separated by V-grooves that snaps along them.

**The microstructure.** Chocolate is a suspension of solid particles, sugar crystals, the non-fat
solids of cocoa and, in milk chocolate, milk powder, in a continuous network of cocoa butter
(Bikos et al. 2021). The particles are refined to a few tens of micrometres: the sugar crystals
of a milk chocolate are 10 to 40 um across, about 20 um on average, the mass refined to 90 % by
volume below 33 um (Bikos et al. 2021). Micro-aerated chocolates hold bubbles of 38 um (sections)
to 45 um (tomography) on average at 10 to 15 % of air (Bikos et al. 2021). The model takes the
recipe as mass fractions of sugar, fat (cocoa butter and milk fat), non-fat cocoa solids and
non-fat milk solids, and their densities, which give the volume fractions of the phases; the
default recipes are assumptions within the minima of Directive 2000/36/EC (chocolate: 35 % of
cocoa solids, 18 % of cocoa butter, 14 % of non-fat cocoa solids; milk chocolate: 25 % of cocoa
solids, 14 % of milk solids, 25 % of fat; white chocolate: 20 % of cocoa butter, 14 % of milk
solids).

**The particles.** A realization places the bubbles first (spheres, by random sequential
addition), then the germs of the particles of each kind, the spheres of their sizes scaled
down to fill about a third of the box, by random sequential addition among the bubbles. The
Laguerre (power) cells of all these spheres, of weights their squared radii, hold each its
sphere: each particle is its cell shrunk about its centroid by a factor ``s_i = min(s_max,
lambda_k (v_i / V_i)^(1/3))`` (``v_i`` the volume of its size, ``V_i`` that of its cell),
``lambda_k`` solved so that the particles of each kind take exactly their volume fraction. The
particles are convex polyhedra with the angular shapes of the cells of a random packing (the
crystals are not their measured shapes: an assumption); they never overlap, the fat fills the
films between them, and the bubbles lie in their own cells.

**Closed forms.** With the mass fractions ``m_k`` and densities ``rho_k``, the volume fraction
of the component ``k`` is ``(1 - phi_air) (m_k / rho_k) / sum_j (m_j / rho_j)``, the density of
the chocolate ``(1 - phi_air) / sum_j (m_j / rho_j)``; the number of particles per unit volume
``phi_k / E[v_k]``, ``E[v] = pi E[d^3] / 6``, and the specific surface of the bubbles
``6 phi_air E[d^2] / E[d^3]``.

**The bar.** :class:`ChocolateBar` is a tablet of ``pieces`` squares of side ``piece_size`` and
``thickness``, separated on one face by V-grooves of depth ``groove_depth``, opening angle
``groove_angle`` and root radius ``groove_radius``, filled with a homogeneous chocolate (phase
1) or with a model (its phases shifted by one), in air (phase 0). Its section across the
grooves breaks in bending (:meth:`ChocolateBarStructure.snap`) by the phase-field cohesive zone
model of :mod:`morphogen.fracture.bending`, whose closed forms bracket the breaking force: the
net section under the groove, and the groove as a crack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.distributions import Distribution, LogNormal
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.seeding import SeedLike, make_rng

FAT, SUGAR, COCOA, MILK, AIR = 0, 1, 2, 3, 4
#: The solid components of a recipe, in the order of its mass fractions, and their phases
COMPONENTS = ("sugar", "fat", "cocoa", "milk")
_PHASE = {"sugar": SUGAR, "fat": FAT, "cocoa": COCOA, "milk": MILK}
#: Mass fractions of sugar, fat (cocoa butter and milk fat), non-fat cocoa solids and non-fat
#: milk solids of three chocolates (assumptions within the minima of Directive 2000/36/EC; the
#: milk chocolate of Bikos et al. 2021 holds 44 % of sugar and 27 % of cocoa fat)
RECIPES = {
    "dark": (0.30, 0.42, 0.28, 0.0),
    "milk": (0.45, 0.31, 0.06, 0.18),
    "white": (0.45, 0.33, 0.0, 0.22),
}
#: Densities of the components (g/cm3): crystalline sucrose 1.587; solid fat 0.92, non-fat
#: cocoa solids 1.45 and non-fat milk solids 1.50 (assumptions)
DENSITIES = (1.587, 0.92, 1.45, 1.50)
#: The largest shrink of a cell into its particle (a film of fat between any two particles)
SHRINK = 0.96
#: The fraction of the box that the spheres of the germs fill (below the jamming of their
#: random sequential addition)
GERM_FILL = 0.33


def recipe_fractions(masses, densities=DENSITIES, air: float = 0.0) -> dict[int, float]:
    """The volume fractions of the phases of a chocolate of mass fractions ``masses`` (sugar,
    fat, non-fat cocoa solids, non-fat milk solids; normalized), ``densities`` (g/cm3) and a
    fraction of ``air``: ``(1 - air) (m_k / rho_k) / sum_j (m_j / rho_j)``."""
    m = np.asarray(masses, dtype=float).reshape(-1)
    rho = np.asarray(densities, dtype=float).reshape(-1)
    if m.shape != (4,) or rho.shape != (4,):
        raise ValueError("recipe: four mass fractions and four densities")
    if np.any(m < 0) or not m.sum() > 0 or np.any(rho <= 0):
        raise ValueError("recipe: non-negative mass fractions, positive densities")
    v = (m / m.sum()) / rho
    v = (1.0 - float(air)) * v / v.sum()
    out = {_PHASE[c]: float(x) for c, x in zip(COMPONENTS, v, strict=True)}
    out[AIR] = float(air)
    return dict(sorted(out.items()))


def chocolate_density(masses, densities=DENSITIES, air: float = 0.0) -> float:
    """The density of a chocolate (g/cm3): ``(1 - air) / sum_j (m_j / rho_j)``."""
    m = np.asarray(masses, dtype=float)
    return float((1.0 - air) / np.sum((m / m.sum()) / np.asarray(densities, dtype=float)))


def _sizes(law: Distribution, rng, target: float) -> np.ndarray:
    """Equivalent diameters drawn from ``law`` until their volumes reach ``target`` (the closest
    count)."""
    if target <= 0:
        return np.zeros(0)
    mean_v = math.pi * law.moment(3) / 6.0
    d = np.zeros(0)
    while True:
        d = np.concatenate([d, law.sample(rng, int(1.1 * target / mean_v) + 16)])
        cum = np.cumsum(math.pi * d**3 / 6.0)
        if cum[-1] >= target:
            break
    k = int(np.searchsorted(cum, target))
    n = k + 1 if k == 0 or cum[k] - target <= target - cum[k - 1] else k
    return d[:n]


def _lifted(points, lengths, periodic: bool) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if periodic:
        p = np.mod(p, lengths)
        p[p >= lengths] = 0.0
    return p


@register_kind
class ChocolateStructure(Microstructure):
    """A realization of :class:`Chocolate`: the ``germs`` of its cells (in the box of the
    domain, or of a larger one about a domain that is not periodic), the ``radii`` of their
    spheres (the weights of the Laguerre cells are their squares), the ``kinds`` of the cells
    (``AIR``: a bubble, the sphere itself; ``SUGAR``, ``COCOA``, ``MILK``: a particle, the cell
    shrunk about its germ by ``shrink``) and the volumes of the particles. A point belongs to the
    cell of least power distance; in a particle when its image ``g + (x - g) / s`` lies in the
    same cell, in a bubble when it lies in the sphere, in the fat otherwise. The labels are the
    cells; the fat between them keeps the label of its cell."""

    kind = "chocolate"
    pointwise = True
    has_labels = True

    def __init__(self, domain, germs, radii, kinds, shrink, volumes=None, box=None, **kwargs):
        super().__init__(domain, **kwargs)
        self.germs = np.ascontiguousarray(germs, dtype=float).reshape(-1, 3)
        n = len(self.germs)
        self.radii = np.asarray(radii, dtype=float).reshape(n)
        self.kinds = np.asarray(kinds, dtype=np.int64).reshape(n)
        self.shrink = np.asarray(shrink, dtype=float).reshape(n)
        self.volumes = None if volumes is None else np.asarray(volumes, dtype=float).reshape(n)
        if box is None:
            box = (domain.lower.tolist(), domain.upper.tolist())
        self.box = (np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float))
        self.periodic = bool(domain.periodic)
        self._tree = None

    @property
    def n_cells(self) -> int:
        return len(self.germs)

    @property
    def cell_phases(self) -> np.ndarray:
        """The phase of the particle or bubble of each cell."""
        return self.kinds.astype(np.uint8)

    # -- cells -------------------------------------------------------------------------------

    def _setup(self) -> None:
        if self._tree is not None:
            return
        from scipy.spatial import cKDTree

        lo, hi = self.box
        self._lengths = hi - lo
        w = self.radii**2
        self._wmax = float(w.max(initial=0.0))
        lift = np.sqrt(np.maximum(self._wmax - w, 0.0))
        data = np.column_stack([_lifted(self.germs - lo, self._lengths, self.periodic), lift])
        boxsize = None
        if self.periodic:
            boxsize = [*self._lengths, 4.0 * (math.sqrt(self._wmax) + 1.0) + 1.0]
        self._tree = cKDTree(data, boxsize=boxsize)
        self._weights = w

    def _query(self, points, k: int = 1):
        self._setup()
        q = _lifted(np.asarray(points, dtype=float) - self.box[0], self._lengths, self.periodic)
        q = np.column_stack([q, np.zeros(len(q))])
        from morphogen import settings

        return self._tree.query(q, k=k, workers=settings.workers())

    def _offset(self, points, cells) -> np.ndarray:
        """``x - g`` of the points from the germs of their cells (the nearest periodic image)."""
        v = np.asarray(points, dtype=float) - self.germs[cells]
        if self.periodic:
            v -= self._lengths * np.round(v / self._lengths)
        return v

    def cell_of(self, points) -> np.ndarray:
        """The cell (germ index) of least power distance of each point."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if not self.n_cells:
            return np.full(len(pts), -1, dtype=np.int64)
        out = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._query(pts[start : start + _CHUNK])[1]
        return out

    def _cell_depth(self, y, cells, k: int = 16) -> np.ndarray:
        """The distance of the points ``y`` to the boundary of the cells ``cells``: the smallest
        distance to the planes between the cell and its neighbours, ``(p_j(y) - p_i(y)) / (2 |g_j
        - g_i|)`` (positive inside the cell; negative outside, the largest distance to the planes
        it lies beyond)."""
        y = np.asarray(y, dtype=float).reshape(-1, 3)
        n = self.n_cells
        out = np.full(len(y), np.inf)
        if n < 2 or not len(y):
            return out
        self._setup()
        k = min(n, k)
        _, idx = self._query(y, k)
        idx = np.asarray(idx).reshape(len(y), k)
        v_i = self._offset(y, cells)  # y - g_i
        p_i = np.einsum("ij,ij->i", v_i, v_i) - self._weights[cells]
        for col in range(k):
            j = idx[:, col]
            other = j != cells
            if not other.any():
                continue
            v_j = self._offset(y[other], j[other])
            p_j = np.einsum("ij,ij->i", v_j, v_j) - self._weights[j[other]]
            gap = np.linalg.norm(v_i[other] - v_j, axis=1)  # |g_j - g_i|
            d = (p_j - p_i[other]) / (2.0 * np.maximum(gap, 1e-300))
            out[other] = np.minimum(out[other], d)
        return out

    def _locate(self, points):
        """The cell of each point, its function (negative inside the particle or the bubble of
        the cell) and whether it lies in it."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        cells = self.cell_of(pts)
        f = np.full(len(pts), np.inf)
        if not self.n_cells:
            return cells, f
        v = self._offset(pts, cells)
        bubble = self.kinds[cells] == AIR
        if bubble.any():
            f[bubble] = np.linalg.norm(v[bubble], axis=1) - self.radii[cells[bubble]]
        part = ~bubble
        if part.any():
            c = cells[part]
            s = self.shrink[c]
            y = self.germs[c] + v[part] / s[:, None]
            f[part] = -s * self._cell_depth(y, c)
        return cells, f

    # -- point queries -------------------------------------------------------------------------

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point: that of the particle or bubble of its cell when it lies in
        it (for a particle: when its image by the inverse shrink lies in the same cell), the fat
        otherwise."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.full(len(pts), FAT, dtype=np.uint8)
        if not self.n_cells:
            return out
        cells = self.cell_of(pts)
        v = self._offset(pts, cells)
        bubble = self.kinds[cells] == AIR
        inside = np.zeros(len(pts), dtype=bool)
        if bubble.any():
            inside[bubble] = np.linalg.norm(v[bubble], axis=1) < self.radii[cells[bubble]]
        part = np.flatnonzero(~bubble)
        if part.size:
            c = cells[part]
            y = self.germs[c] + v[part] / self.shrink[c][:, None]
            inside[part] = self.cell_of(y) == c
        out[inside] = self.kinds[cells[inside]]
        return out

    def labels_at(self, points) -> np.ndarray:
        """The cell of each point (the particle or bubble, or the fat about it)."""
        return self.cell_of(points)

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == SUGAR

    def implicit_phases(self) -> list[int]:
        return sorted({FAT} | {int(k) for k in np.unique(self.kinds)})

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases: in the cell of a particle, its signed distance
        (the scaled distance of the image to the planes of the cell), or that of a bubble; the
        fat minus it; the other phases ``reach`` (clipped to ``[-reach, reach]``; ``reach``
        defaults to the largest radius)."""
        if not np.isfinite(reach):
            reach = float(self.radii.max(initial=1.0))
        cells, f = self._locate(points)
        f = np.clip(f, -reach, reach)
        out = {}
        for k in self.implicit_phases():
            if k == FAT:
                out[k] = -f
            else:
                out[k] = np.where(self.kinds[cells] == k, f, reach)
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        return self.phase_level_sets_at(points, reach)[SUGAR]

    # -- grids ---------------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what: str, phase: int | None = None, band: float = 0.0):
        n = int(np.prod(grid.shape))
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float32}[what]
        out = np.empty(n, dtype=dtype)
        pts_all = None
        nx, ny, nz = (int(v) for v in grid.shape)
        step = max(1, _CHUNK // max(nx * ny, 1))
        flat = out.reshape(nx, ny, nz)
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            pts_all = grid.center_points(k0, k1)
            if what == "phase":
                values = self.phases_at(pts_all)
            elif what == "label":
                values = self.labels_at(pts_all)
            else:
                values = self.phase_level_sets_at(pts_all, band)[phase]
            flat[:, :, k0:k1] = values.reshape(nx, ny, k1 - k0)
        return flat

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, "phase") == SUGAR).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the cells (int32): each particle or bubble with the fat about it."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None, grid=None):
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        from morphogen.models.implicit import band_of

        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "function", phase, band_of(grid))
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(SUGAR, shape, voxel_size=voxel_size, grid=grid)

    # -- measures ------------------------------------------------------------------------------

    def phase_fractions(self) -> dict[int, float]:
        """The volume fractions of the phases in a periodic box: the particles and bubbles of
        the cells (the volumes of the particles from those of their cells, estimated on random
        points at the generation: within a few 1e-4), the fat the rest."""
        if self.volumes is None or not self.periodic:
            raise ValueError("phase_fractions: a periodic realization")
        out = {}
        for k in (SUGAR, COCOA, MILK, AIR):
            out[k] = float(self.volumes[self.kinds == k].sum() / self.domain.volume)
        out[FAT] = 1.0 - sum(out.values())
        return {k: out[k] for k in sorted(out)}

    def particle_sizes(self) -> dict[int, np.ndarray]:
        """The equivalent diameters of the particles and bubbles of each kind,
        ``(6 V / pi)^(1/3)``."""
        if self.volumes is None:
            raise ValueError("particle_sizes: the volumes of the particles are unknown")
        d = np.cbrt(6.0 * self.volumes / math.pi)
        return {int(k): d[self.kinds == k] for k in np.unique(self.kinds)}

    def summary(self) -> dict:
        out = {"n_particles": int(np.sum(self.kinds != AIR)),
               "n_bubbles": int(np.sum(self.kinds == AIR))}  # fmt: skip
        if self.volumes is not None and self.periodic:
            for k, key in ((SUGAR, "sugar"), (COCOA, "cocoa"), (MILK, "milk"), (AIR, "air")):
                out[f"{key}_fraction"] = self.phase_fractions()[k]
        return out

    def _geometry(self) -> dict:
        return {
            "germs": self.germs.tolist(),
            "radii": self.radii.tolist(),
            "kinds": self.kinds.tolist(),
            "shrink": self.shrink.tolist(),
            "volumes": None if self.volumes is None else self.volumes.tolist(),
            "box": [self.box[0].tolist(), self.box[1].tolist()],
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["germs"], g["radii"], g["kinds"], g["shrink"], g.get("volumes"),
                   g.get("box"), **kwargs)  # fmt: skip


#: Points per query of the cells (bounds the memory of large grids)
_CHUNK = 1 << 18
#: The random points per cell that estimate the volumes of the cells
_SAMPLES = 400


def cell_volumes(structure: ChocolateStructure, rng, samples: int = _SAMPLES) -> np.ndarray:
    """The volumes of the cells of a structure, estimated on ``samples`` uniform random points per
    cell of its box (in total at least 200 000)."""
    lo, hi = structure.box
    n = max(samples * structure.n_cells, 200_000)
    counts = np.zeros(structure.n_cells)
    for start in range(0, n, _CHUNK):
        m = min(_CHUNK, n - start)
        pts = lo + rng.random((m, 3)) * (hi - lo)
        counts += np.bincount(structure.cell_of(pts), minlength=structure.n_cells)
    return counts / n * float(np.prod(hi - lo))


@register
@dataclass(frozen=True)
class Chocolate(Model):
    """Chocolate: sugar crystals, non-fat cocoa solids and milk solids in a continuous phase of
    fat (cocoa butter and milk fat), with the bubbles of aerated chocolates. A recipe (dark,
    milk, white, or mass fractions) sets the volume fractions; the particles are the Laguerre
    cells of a random packing shrunk about their germs, convex polyhedra that never touch (see
    :mod:`morphogen.models.chocolate`)."""

    name = "chocolate"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {
        FAT: "fat (cocoa butter)",
        SUGAR: "sugar crystals",
        COCOA: "cocoa solids",
        MILK: "milk solids",
        AIR: "air bubbles",
    }
    count_label = "particles"
    has_level_set: ClassVar[bool] = False

    recipe: str = param(
        "milk",
        doc="The recipe: dark, milk or white (mass fractions of sugar, fat, cocoa and milk "
        "solids), unless masses are given",
        kind="str",
    )
    masses: tuple[float, ...] | None = param(
        None,
        doc="The mass fractions of sugar, fat (cocoa butter and milk fat), non-fat cocoa solids "
        "and non-fat milk solids (normalized), instead of a recipe",
        kind="floats",
    )
    densities: tuple[float, ...] = param(
        DENSITIES,
        doc="The densities of sugar, fat, non-fat cocoa solids and non-fat milk solids (g/cm3)",
        kind="floats",
    )
    air_fraction: float = param(
        0.0, doc="The volume fraction of air bubbles (aerated chocolate)", kind="fraction"
    )
    sugar_size: Distribution = param(
        LogNormal(20.0, 7.0),
        doc="The equivalent diameter of the sugar crystals (a number or a law)",
        kind="distribution",
        unit="length",
    )
    cocoa_size: Distribution = param(
        LogNormal(8.0, 3.0),
        doc="The equivalent diameter of the particles of non-fat cocoa solids",
        kind="distribution",
        unit="length",
    )
    milk_size: Distribution = param(
        LogNormal(15.0, 5.0),
        doc="The equivalent diameter of the particles of milk solids",
        kind="distribution",
        unit="length",
    )
    bubble_size: Distribution = param(
        LogNormal(45.0, 15.0),
        doc="The diameter of the air bubbles",
        kind="distribution",
        unit="length",
    )

    def _validate(self) -> None:
        if self.masses is None and self.recipe not in RECIPES:
            raise ValueError(f"recipe: one of {', '.join(RECIPES)}, or give masses")
        if self.masses is not None and len(self.masses) != 4:
            raise ValueError("masses: four mass fractions (sugar, fat, cocoa, milk)")
        if len(self.densities) != 4:
            raise ValueError("densities: four densities (sugar, fat, cocoa, milk)")
        check_fraction(self.air_fraction, "air_fraction", open_interval=False)
        if self.air_fraction > 0.3:
            raise ValueError("air_fraction: at most 0.3 (the bubbles are placed without overlap)")
        f = recipe_fractions(self.mass_fractions, self.densities, self.air_fraction)
        if f[SUGAR] + f[COCOA] + f[MILK] > 0.75:
            raise ValueError("the recipe: at most 0.75 of particles by volume")

    @property
    def mass_fractions(self) -> tuple[float, float, float, float]:
        """The mass fractions of sugar, fat, cocoa and milk solids (normalized)."""
        m = np.asarray(self.masses if self.masses is not None else RECIPES[self.recipe], float)
        return tuple(float(x) for x in m / m.sum())

    def volume_fractions(self) -> dict[int, float]:
        """The volume fractions of the phases (:func:`recipe_fractions`)."""
        return recipe_fractions(self.mass_fractions, self.densities, self.air_fraction)

    def _laws(self) -> dict[int, Distribution]:
        return {SUGAR: self.sugar_size, COCOA: self.cocoa_size, MILK: self.milk_size,
                AIR: self.bubble_size}  # fmt: skip

    def active_phases(self) -> dict[int, str]:
        f = self.volume_fractions()
        return {k: v for k, v in self.phases.items() if k == FAT or f.get(k, 0.0) > 0}

    def expected_count(self, domain: Domain) -> float:
        """The mean number of particles (of sugar, cocoa and milk) in the domain."""
        f, laws = self.volume_fractions(), self._laws()
        return float(sum(f[k] / (math.pi * laws[k].moment(3) / 6.0) for k in (SUGAR, COCOA, MILK)
                         if f[k] > 0) * domain.volume)  # fmt: skip

    def generate(self, domain: Domain, seed: SeedLike = None) -> ChocolateStructure:
        rng, seed_info = make_rng(seed)
        laws = self._laws()
        margin = max(laws[k].upper() for k in laws)
        box_domain = domain if domain.periodic else domain.dilated(margin)
        box = np.asarray(box_domain.lengths, dtype=float)
        volume = float(np.prod(box))
        f = self.volume_fractions()
        kinds_of = (SUGAR, COCOA, MILK)
        solid = sum(f[k] for k in kinds_of)
        # the bubbles (their diameters) and the sizes of the particles
        bubbles = _sizes(laws[AIR], rng, f[AIR] * volume)
        sizes = {k: _sizes(laws[k], rng, f[k] * volume) for k in kinds_of}
        kinds = np.concatenate([np.full(len(bubbles), AIR)]
                               + [np.full(len(sizes[k]), k) for k in kinds_of])  # fmt: skip
        nominal = np.concatenate([bubbles] + [sizes[k] for k in kinds_of])
        n = len(kinds)
        if n and np.any(box < 2.0 * float(nominal.max())):
            raise ValueError(
                "chocolate: the box must span twice the largest diameter of the bubbles and "
                "particles"
            )
        # the germs of the particles: spheres of their sizes scaled by c_k, with the bubbles,
        # to fill GERM_FILL of the box; c_k raised for a kind whose cells are too small
        scale = {k: min(0.9, (max(GERM_FILL - f[AIR], 0.05) / max(solid, 1e-12)) ** (1 / 3))
                 for k in kinds_of}  # fmt: skip
        structure = None
        for _ in range(4):
            radii = 0.5 * nominal * np.array([1.0 if k == AIR else scale[k] for k in kinds])
            centres = np.zeros((0, 3))
            if n:
                centres = box_domain.lower + _addition(radii, box, rng)
            structure = ChocolateStructure(domain, centres, radii, kinds, np.ones(n),
                                           box=(box_domain.lower, box_domain.upper),
                                           model=self, seed=seed_info)  # fmt: skip
            if not n:
                break
            cells = cell_volumes(structure, rng)
            shrink, short = _shrinks(cells, nominal, kinds, {k: f[k] * volume for k in kinds_of})
            if not short:
                break
            for k, need in short.items():
                scale[k] = min(1.0, scale[k] * need ** (1.0 / 3.0))
        else:
            raise ValueError(
                "chocolate: the cells of the particles cannot hold the volume fractions of the "
                "recipe: lower the fractions of the particles or of the air"
            )
        if n:
            volumes = np.where(kinds == AIR, math.pi * nominal**3 / 6.0, shrink**3 * cells)
            structure = ChocolateStructure(domain, structure.germs, structure.radii, kinds,
                                           np.where(kinds == AIR, 1.0, shrink), volumes,
                                           box=(box_domain.lower, box_domain.upper), model=self,
                                           seed=seed_info)  # fmt: skip
        return structure

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fractions of the phases, the density of the chocolate (g/cm3), the number
        of particles of each kind per unit volume and the specific surface of the bubbles."""
        f, laws = self.volume_fractions(), self._laws()
        out = {
            "fat_fraction": f[FAT],
            "sugar_fraction": f[SUGAR],
            "cocoa_fraction": f[COCOA],
            "milk_fraction": f[MILK],
            "air_fraction": f[AIR],
            "solid_fraction": f[SUGAR] + f[COCOA] + f[MILK],
            "density": chocolate_density(self.mass_fractions, self.densities, f[AIR]),
        }
        for k, key in ((SUGAR, "sugar"), (COCOA, "cocoa"), (MILK, "milk"), (AIR, "bubble")):
            v = math.pi * laws[k].moment(3) / 6.0
            out[f"{key}_density"] = f[k] / v if f[k] > 0 else 0.0
        if f[AIR] > 0:
            out["bubble_specific_surface"] = (6.0 * f[AIR] * laws[AIR].moment(2)
                                              / laws[AIR].moment(3))  # fmt: skip
        return out


def _addition(radii, box, rng) -> np.ndarray:
    """Centres in ``[0, box)`` of spheres of ``radii`` placed without overlap by random
    sequential addition, the largest first."""
    from morphogen.kernels.rsa import random_sequential_addition

    order = np.argsort(-radii, kind="stable")
    pos = random_sequential_addition(radii[order], np.asarray(box, dtype=float), 0.0, rng,
                                     max_attempts=20_000 * len(radii) + 100_000)  # fmt: skip
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _shrinks(cells, nominal, kinds, targets) -> tuple[np.ndarray, dict]:
    """The shrinks of the cells of the particles (see the module), and for each kind whose cells
    cannot hold its volume the factor by which they lack it."""
    shrink = np.ones(len(kinds))
    short = {}
    for kind, target in targets.items():
        members = np.flatnonzero(kinds == kind)
        if not len(members) or target <= 0:
            continue
        cell_v = np.maximum(cells[members], 1e-300)
        ratio = np.cbrt(math.pi * nominal[members] ** 3 / 6.0 / cell_v)
        reach = float(np.sum(SHRINK**3 * cell_v))
        if target > 0.98 * reach:
            short[kind] = 1.15 * target / reach
            continue

        def taken(lam, ratio=ratio, cell_v=cell_v):
            return float(np.sum(np.minimum(SHRINK, lam * ratio) ** 3 * cell_v))

        lo, hi = 0.0, 1.0
        while taken(hi) < target:
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if taken(mid) < target else (lo, mid)
        shrink[members] = np.minimum(SHRINK, hi * ratio)
    return shrink, short


# ----------------------------------------------------------------------------------------
# The bar

FACES = ("top", "bottom")
LOADS = ("three_point", "four_point")


def _box_distance(p, lower, upper) -> np.ndarray:
    """The signed distance to an axis-aligned box."""
    centre, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    q = np.abs(p - centre) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    return outside + np.minimum(q.max(axis=1), 0.0)


def groove_distance(u, depth, groove_depth: float, angle: float, radius: float = 0.0):
    """The signed distance (negative inside) to a V-groove of the face of a slab: ``u`` the
    distance to the line of the groove in the face, ``depth`` the depth below the face,
    ``groove_depth`` that of the root, ``angle`` the opening of the V (degrees) and ``radius``
    that of its rounded root. The groove is the wedge of half angle ``beta`` opened (in the sense
    of mathematical morphology) by a disc of the radius: the distance to the wedge whose apex
    is the centre of the root, less the radius."""
    beta = math.radians(0.5 * float(angle))
    sb, cb = math.sin(beta), math.cos(beta)
    u = np.abs(np.asarray(u, dtype=float))
    w = (float(groove_depth) - float(radius)) - np.asarray(depth, dtype=float)
    along = u * sb + w * cb
    side = u * cb - w * sb
    return np.where(along >= 0.0, side, np.hypot(u, w)) - float(radius)


@register_kind
class ChocolateBarStructure(Microstructure):
    """A chocolate bar (:class:`ChocolateBar`): a tablet of ``pieces`` squares of side
    ``piece_size`` and ``thickness`` whose corner is ``lower``, V-grooves of ``groove_depth``,
    ``groove_angle`` and ``groove_radius`` between the squares on its ``face``, and a ``filling``
    (a realization whose phases, shifted by one, fill the bar; None: phase 1)."""

    kind = "chocolate_bar"
    pointwise = True

    def __init__(self, domain, lower, pieces, piece_size, thickness, groove_depth, groove_angle,
                 groove_radius=0.0, face="top", filling=None, **kwargs):  # fmt: skip
        super().__init__(domain, **kwargs)
        self.lower = np.asarray(lower, dtype=float).reshape(3)
        self.pieces = tuple(int(n) for n in pieces)
        self.piece_size = tuple(float(p) for p in piece_size)
        self.thickness = float(thickness)
        self.groove_depth = float(groove_depth)
        self.groove_angle = float(groove_angle)
        self.groove_radius = float(groove_radius)
        self.face = str(face)
        self.filling = filling
        self.upper = self.lower + np.array(
            [self.pieces[0] * self.piece_size[0], self.pieces[1] * self.piece_size[1],
             self.thickness])  # fmt: skip

    # -- the shape ----------------------------------------------------------------------------

    def grooves(self, axis: int) -> np.ndarray:
        """The positions along ``axis`` (0 or 1) of the grooves across it."""
        n, p = self.pieces[axis], self.piece_size[axis]
        return self.lower[axis] + p * np.arange(1, n)

    def bar_distance(self, points) -> np.ndarray:
        """The implicit function of the bar (negative inside): the signed distance to its box,
        cut by the nearest groove along each axis (exact away from their corners)."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        out = _box_distance(p, self.lower, self.upper)
        depth = self.upper[2] - p[:, 2] if self.face == "top" else p[:, 2] - self.lower[2]
        for axis in (0, 1):
            lines = self.grooves(axis)
            if not len(lines):
                continue
            k = np.clip(np.rint((p[:, axis] - self.lower[axis]) / self.piece_size[axis]),
                        1, len(lines)).astype(np.int64) - 1  # fmt: skip
            g = groove_distance(p[:, axis] - lines[k], depth, self.groove_depth,
                                self.groove_angle, self.groove_radius)  # fmt: skip
            out = np.maximum(out, -g)
        return out

    def implicit_phases(self) -> list[int]:
        if self.filling is None:
            return [0, 1]
        return [0] + [k + 1 for k in self.filling.implicit_phases()]

    @property
    def has_level_set(self) -> bool:
        return self.filling is None

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point: air (0) outside the bar, the chocolate (1) or the phase of
        the filling plus one inside."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        inside = self.bar_distance(p) <= 0.0
        out = np.zeros(len(p), dtype=np.uint8)
        if self.filling is None:
            out[inside] = 1
            return out
        values = self.filling.phase_level_sets_at(p[inside], np.inf)
        keys = sorted(values)
        stack = np.stack([np.asarray(values[k], dtype=float) for k in keys])
        out[inside] = np.asarray(keys, dtype=np.uint8)[np.argmin(stack, axis=0)] + 1
        return out

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases: minus that of the bar for the air, that of the
        bar for the chocolate, and the intersections of the bar with the phases of the filling
        (``max``), clipped to ``[-reach, reach]``."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        bar = self.bar_distance(p)
        out = {0: -bar}
        if self.filling is None:
            out[1] = bar
        else:
            values = self.filling.phase_level_sets_at(p, reach)
            for k, f in values.items():
                out[int(k) + 1] = np.maximum(bar, np.asarray(f, dtype=float))
        return {k: np.clip(f, -reach, reach) for k, f in out.items()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        values = self.phase_level_sets_at(points, reach)
        if 1 not in values:
            raise NotImplementedError("chocolate bar: its filling has no phase 0")
        return values[1]

    def phase_level_set(self, phase: int, shape=None, *, voxel_size=None, grid=None):
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        from morphogen.models.implicit import band_of

        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        data = self.phase_level_sets_at(grid.center_points(), band)[phase]
        return VoxelImage.from_grid(data.reshape(grid.shape).astype(np.float32), grid,
                                    name="level_set", metadata=self.image_metadata())  # fmt: skip

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        if ss == 1:
            data = self.phases_at(grid.center_points()).reshape(grid.shape)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self.phases_at(fine.center_points()) == 1).astype(np.float32).reshape(fine.shape)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    # -- measures ------------------------------------------------------------------------------

    def volume(self) -> float:
        """The volume of the bar, exact: the box less the prisms of the grooves (their V
        sections less the parts cut by the rounded roots, the crossings counted once)."""
        beta = math.radians(0.5 * self.groove_angle)
        r, a = self.groove_radius, self.groove_depth
        # the section of a groove: the triangle of the virtual sharp apex, less the root
        apex = a + r * (1.0 / math.sin(beta) - 1.0)  # its depth
        triangle = apex * apex * math.tan(beta)
        # the part of the triangle below the root circle (a kite less the sector)
        cut = r * r * (1.0 / math.tan(beta) - (0.5 * math.pi - beta))
        area = triangle - cut
        total = float(np.prod(self.upper - self.lower))
        nx, ny = self.pieces
        lx, ly = self.upper[0] - self.lower[0], self.upper[1] - self.lower[1]
        total -= (nx - 1) * area * ly + (ny - 1) * area * lx
        # the crossings: the intersection of two perpendicular grooves, counted twice
        total += (nx - 1) * (ny - 1) * self._crossing(apex, beta, r)
        return total

    @staticmethod
    def _crossing(apex: float, beta: float, r: float, n: int = 400) -> float:
        """The volume common to two perpendicular grooves (a pyramid of square sections, its
        tip rounded): integrated over the depth."""
        z = (np.arange(n) + 0.5) / n * apex
        half = (apex - z) * math.tan(beta)  # the half width at the depth z (sharp)
        if r > 0:
            g = groove_distance(np.zeros(1), z, apex - r * (1.0 / math.sin(beta) - 1.0),
                                math.degrees(2 * beta), r)  # fmt: skip
            del g
            # the half width of the rounded groove at the depth z
            centre = apex - r / math.sin(beta)
            w = np.where(z <= centre, half, np.sqrt(np.maximum(r * r - (z - centre) ** 2, 0.0))
                         * (z <= centre + r))  # fmt: skip
            half = np.where(z > centre, w, half)
        return float(np.sum((2.0 * half) ** 2) * apex / n)

    def net_section(self) -> float:
        """The depth of the bar under the root of a groove (the ligament that breaks)."""
        return self.thickness - self.groove_depth

    # -- sections and fracture -----------------------------------------------------------------

    def section(self, pixel: float, *, y: float | None = None, supersampling: int = 4,
                grooves_down: bool = True) -> dict:  # fmt: skip
        """The section of the bar by the plane ``y`` (the middle of the row of squares nearest
        the middle of the bar by default), across the grooves along ``x``, on square pixels: the
        phases ``(nx, nz)`` (``x`` along the bar, ``z`` across, up), the partial volumes of the
        chocolate (``fractions``, by ``supersampling``), the ``pixel`` size, the positions
        ``grooves`` of the grooves along the section (from its left end) and its ``origin``.
        ``grooves_down``: turned so that the grooved face is the lowest (the face in tension of
        a bend that opens the grooves)."""
        if y is None:
            k = self.pieces[1] // 2
            y = self.lower[1] + (k + 0.5) * self.piece_size[1] if self.pieces[1] % 2 else (
                self.lower[1] + (k - 0.5) * self.piece_size[1])  # fmt: skip
        h = float(pixel)
        nx = round((self.upper[0] - self.lower[0]) / h)
        nz = round(self.thickness / h)
        ss = int(supersampling)
        x = self.lower[0] + (np.arange(nx * ss) + 0.5) * h / ss
        z = self.lower[2] + (np.arange(nz * ss) + 0.5) * h / ss
        xx, zz = np.meshgrid(x, z, indexing="ij")
        pts = np.column_stack([xx.ravel(), np.full(xx.size, float(y)), zz.ravel()])
        fine = self.phases_at(pts).reshape(nx * ss, nz * ss)
        solid = (fine > 0).reshape(nx, ss, nz, ss).mean(axis=(1, 3))
        cx = self.lower[0] + (np.arange(nx) + 0.5) * h
        cz = self.lower[2] + (np.arange(nz) + 0.5) * h
        cxx, czz = np.meshgrid(cx, cz, indexing="ij")
        centre = np.column_stack([cxx.ravel(), np.full(cxx.size, float(y)), czz.ravel()])
        phases = self.phases_at(centre).reshape(nx, nz)
        # a pixel partly in the chocolate: of its phase, or of chocolate if its centre is out
        phases = np.where((phases == 0) & (solid > 0), 1, phases)
        flip = grooves_down and self.face == "top"
        if flip:
            phases, solid = phases[:, ::-1], solid[:, ::-1]
        return {
            "phases": phases,
            "fractions": solid,
            "pixel": h,
            "grooves": self.grooves(0) - self.lower[0],
            "origin": (float(self.lower[0]), float(y), float(self.lower[2])),
            "flipped": flip,
        }

    def snap(
        self,
        materials=None,
        *,
        pixel: float,
        length: float | None = None,
        load: str = "three_point",
        groove: int | None = None,
        span: float | None = None,
        inner_span: float | None = None,
        deflection: float | None = None,
        steps: int = 60,
        plane: str = "strain",
        y: float | None = None,
        **options,
    ):
        """Snap the bar along a groove: the section across the grooves (:meth:`section`, the
        grooves down) broken in three- or four-point bending (``load``) by the phase-field
        cohesive zone model (:class:`~morphogen.fracture.bending.BendingSpecimen`), centred on
        the groove of index ``groove`` (the middle one by default). The supports lie under the
        middles of the squares one and a half squares from the groove (``span``), the nose on the
        groove (three points) or the noses under the middles of the two squares beside it (four
        points, ``inner_span``). ``materials``: those of the phases of the section (default: the
        chocolate of :data:`CHOCOLATE`, in mm and MPa); ``length``: the regularization length
        (two pixels by default); ``deflection``: the largest deflection (by default, three times
        that at which the net section reaches its strength, the bar as stiff as its whole
        depth). Returns the :class:`~morphogen.fracture.bending.BendingFracture`, its ``info``
        holding the closed forms of the groove (net section, crack, beam) and the section."""
        from morphogen.fracture.bending import (
            BendingSpecimen,
            beam_stiffness,
            lefm_force,
            net_section_force,
            notch_exponent,
        )

        if load not in LOADS:
            raise ValueError(f"load: one of {LOADS}")
        sec = self.section(pixel, y=y)
        lines = sec["grooves"]
        if not len(lines):
            raise ValueError("snap: a bar of one square along x has no groove to snap")
        k = len(lines) // 2 if groove is None else int(groove)
        centre = float(lines[k])
        p = self.piece_size[0]
        span = 3.0 * p if span is None else float(span)
        if load == "four_point" and inner_span is None:
            inner_span = p
        if load == "three_point":
            inner_span = None
        mats = dict(CHOCOLATE_SECTION) if materials is None else dict(materials)
        if self.filling is None:
            mats.setdefault(0, None)
        solid = mats.get(1)
        ell = 2.0 * float(pixel) if length is None else float(length)
        specimen = BendingSpecimen(sec["phases"], pixel, mats, length=ell, span=span,
                                   inner_span=inner_span, center=centre, plane=plane,
                                   fractions=sec["fractions"], **options)  # fmt: skip
        w, a = self.thickness, self.groove_depth
        forms = {"net_section": self.net_section(), "exponent": notch_exponent(self.groove_angle)}
        if solid is not None:
            from morphogen.fracture.bending import SectionSolid

            s = SectionSolid.from_config(solid)
            forms["beam_stiffness"] = beam_stiffness(
                s.young, s.poisson, w, span, inner_span=inner_span, plane=plane
            )
            forms["net_beam_stiffness"] = beam_stiffness(
                s.young, s.poisson, w - a, span, inner_span=inner_span, plane=plane
            )
            if s.breaks:
                forms["net_section_force"] = net_section_force(s.strength, w, a, span,
                                                               inner_span=inner_span)  # fmt: skip
                forms["crack_force"] = lefm_force(s.toughness, s.young, s.poisson, w, a, span,
                                                  inner_span=inner_span, plane=plane,
                                                  load="bending")  # fmt: skip
                forms["characteristic_length"] = s.characteristic_length
        if deflection is None:
            f = forms.get("net_section_force")
            k_beam = forms.get("beam_stiffness")
            deflection = 3.0 * f / k_beam if f and k_beam else 0.05 * w
        res = specimen.run(deflection, steps)
        res.info.update(forms)
        res.info["section"] = sec
        return res

    # -- description ---------------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"pieces": list(self.pieces), "volume": self.volume() if self.filling is None
               else float("nan")}  # fmt: skip
        if self.filling is not None:
            out.update({f"filling_{k}": v for k, v in self.filling.summary().items()})
        return out

    def _geometry(self) -> dict:
        return {
            "lower": self.lower.tolist(),
            "pieces": list(self.pieces),
            "piece_size": list(self.piece_size),
            "thickness": self.thickness,
            "groove_depth": self.groove_depth,
            "groove_angle": self.groove_angle,
            "groove_radius": self.groove_radius,
            "face": self.face,
            "filling": None if self.filling is None else self.filling.to_dict(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        filling = None if g.get("filling") is None else Microstructure.from_dict(g["filling"])
        return cls(domain, g["lower"], g["pieces"], g["piece_size"], g["thickness"],
                   g["groove_depth"], g["groove_angle"], g.get("groove_radius", 0.0),
                   g.get("face", "top"), filling, **kwargs)  # fmt: skip


#: The chocolate of a section in bending, in mm and MPa (``G_c`` in N/mm): a milk chocolate at
#: 20 C, its modulus and toughness measured by Bikos et al. (2021) at a crosshead speed of 0.2
#: mm/s (450 MPa, 9 J/m2); its Poisson's ratio (0.45) and tensile strength (2 MPa) assumptions
CHOCOLATE = {"young": 450.0, "poisson": 0.45, "strength": 2.0, "toughness": 0.009}
#: The phases of a section of a homogeneous bar: the air and the chocolate
CHOCOLATE_SECTION = {0: None, 1: CHOCOLATE}


@register
@dataclass(frozen=True)
class ChocolateBar(Model):
    """A chocolate bar: a tablet of squares separated by V-grooves on one face (their depth,
    opening angle and root radius), filled with a homogeneous chocolate or with a model (its
    phases shifted by one), in air; its section across the grooves snaps in bending by the
    phase-field cohesive zone model (see :mod:`morphogen.models.chocolate`)."""

    name = "chocolate_bar"
    family = "Food microstructures"
    phases: ClassVar[dict[int, str]] = {0: "air", 1: "chocolate"}
    count_label = "squares"

    pieces: tuple[int, ...] = param(
        (4, 2), doc="The number of squares along x and along y", kind="ints"
    )
    piece_size: tuple[float, ...] = param(
        (20.0,),
        doc="The side of the squares (one value, or along x and y)",
        kind="floats",
        unit="length",
    )
    thickness: float = param(8.0, doc="The thickness of the bar (along z)", unit="length")
    groove_depth: float = param(3.0, doc="The depth of the V-grooves", unit="length")
    groove_angle: float = param(90.0, doc="The opening angle of the V-grooves", unit="deg")
    groove_radius: float = param(0.0, doc="The radius of the rounded root of the grooves",
                                 unit="length")  # fmt: skip
    face: str = param("top", doc="The face of the grooves: top (z high) or bottom", kind="str")
    filling: Model | None = param(
        None,
        doc="A model filling the bar (its phases shifted by one: a chocolate with its bubbles, "
        "inclusions); none: a homogeneous chocolate",
        kind="model",
    )

    def _validate(self) -> None:
        if len(self.pieces) not in (1, 2) or min(self.pieces) < 1:
            raise ValueError("pieces: one or two positive numbers of squares")
        if len(self.piece_size) not in (1, 2) or min(self.piece_size) <= 0:
            raise ValueError("piece_size: one or two positive lengths")
        check_positive(self.thickness, "thickness")
        if not 0.0 < self.groove_depth < self.thickness:
            raise ValueError("groove_depth: positive, below the thickness")
        if not 0.0 < self.groove_angle < 180.0:
            raise ValueError("groove_angle: in (0, 180) degrees")
        check_positive(self.groove_radius, "groove_radius", allow_zero=True)
        beta = math.radians(0.5 * self.groove_angle)
        apex = self.groove_depth + self.groove_radius * (1.0 / math.sin(beta) - 1.0)
        if 2.0 * apex * math.tan(beta) >= min(self._sizes()):
            raise ValueError(
                "groove_depth, groove_angle: the grooves are wider than the squares at the face"
            )
        if self.face not in FACES:
            raise ValueError(f"face: one of {FACES}")

    def _counts(self) -> tuple[int, int]:
        return (self.pieces[0], self.pieces[-1])

    def _sizes(self) -> tuple[float, float]:
        return (self.piece_size[0], self.piece_size[-1])

    def active_phases(self) -> dict[int, str]:
        if self.filling is None:
            return dict(self.phases)
        out = {0: "air"}
        out.update({k + 1: v for k, v in self.filling.active_phases().items()})
        return out

    @property
    def has_level_set(self) -> bool:  # type: ignore[override]
        return self.filling is None

    def generate(self, domain: Domain, seed: SeedLike = None) -> ChocolateBarStructure:
        rng, seed_info = make_rng(seed)
        nx, ny = self._counts()
        px, py = self._sizes()
        size = np.array([nx * px, ny * py, self.thickness])
        if np.any(size > np.asarray(domain.lengths) * (1.0 + 1e-9)):
            raise ValueError(
                f"chocolate_bar: the bar ({size[0]:g} x {size[1]:g} x {size[2]:g}) does not fit "
                "in the domain"
            )
        lower = np.asarray(domain.center) - 0.5 * size
        filling = None
        if self.filling is not None:
            inner = Domain(size=tuple(size), origin=tuple(lower), periodic=False,
                           unit=domain.unit)  # fmt: skip
            filling = self.filling.generate(inner, rng)
        return ChocolateBarStructure(domain, lower, (nx, ny), (px, py), self.thickness,
                                     self.groove_depth, self.groove_angle, self.groove_radius,
                                     self.face, filling, model=self, seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        nx, ny = self._counts()
        return float(nx * ny)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The net section under a groove, the exponent of the stress at the root of a sharp V
        (Williams), the volume of the bar and its fraction of the domain (a homogeneous bar)."""
        from morphogen.fracture.bending import notch_exponent

        nx, ny = self._counts()
        px, py = self._sizes()
        out = {
            "net_section": self.thickness - self.groove_depth,
            "groove_ratio": self.groove_depth / self.thickness,
            "notch_exponent": notch_exponent(self.groove_angle),
        }
        bar = ChocolateBarStructure(
            domain or Domain(size=(nx * px, ny * py, self.thickness), periodic=False),
            (0.0, 0.0, 0.0), (nx, ny), (px, py), self.thickness, self.groove_depth,
            self.groove_angle, self.groove_radius, self.face,
        )  # fmt: skip
        out["volume"] = bar.volume()
        if domain is not None:
            out["volume_fraction"] = out["volume"] / domain.volume
        return out
