"""Polycrystals with defects: pores and precipitates in the grains, on the faces between them,
along their triple lines and at their quadruple points, zones free of precipitates along the
boundaries, and films and cracks on chosen boundaries.

The grains are the cells of a Laguerre tessellation of packed spheres of a law of equivalent
diameters (``grain_size``; a Voronoi tessellation for fewer than thirty), each of a crystal.
The ``defects`` are populations, each a mapping:

* ``{kind: pores | precipitates, site: bulk | faces | edges | vertices, ...}``: particles of
  a law of equivalent diameters (``diameter``) at a volume ``fraction`` of the box or a
  ``number_density``, placed without overlap with one another (random sequential addition
  of candidates drawn on their sites, each kept when it overlaps none of those kept):

  - ``bulk``: uniform in the grains, at least ``pfz`` (a precipitate-free zone) from the
    boundaries, of a ``shape`` (:func:`~morphogen.models.particles.shape_spec`) turned at
    random or on the variants of a family of the crystal of its grain (``orientation:
    '{100}'``: the plates of an ageing);
  - ``faces``: on the boundaries between two grains, uniform over their areas: lenses of two
    spherical caps meeting at the ``dihedral_angle`` ``ψ`` of the boundary (their thickness
    over their diameter ``tan(ψ/4)``, a sphere at 180°), along the normal of the face (the
    cavities of creep, the precipitates of the boundaries);
  - ``edges``: along the triple lines, uniform over their lengths: needles along the line
    (``aspect_ratio``, their length over their diameter);
  - ``vertices``: spheres at the quadruple points;

* ``{kind: films | cracks, fraction: ..., thickness: ...}``: a ``fraction`` of the area of the
  boundaries, faces drawn at random — or among those whose normal is within ``angle`` degrees
  of ``normal`` (the boundaries across a load: the cavities and cracks of creep) — covered by
  a layer of a ``thickness`` about their plane: a film of a phase of its own (the wetting of a
  liquid, a segregation), or a crack, a void.

The phases: 1 the grains, 0 the voids (pores and cracks), 2 the precipitates, 3 the films. The
labels: the grains, then the particles, then the films and the cracks; each with its crystal
(the precipitates of the variants of their grain, the grains of their own). The functions of
the phases are the signed distances of their voxels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from morphogen.distributions import Constant, Distribution, distribution_from_config
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import convex as K
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.particles import (
    POLYHEDRA,
    Bodies,
    ParticleStructure,
    PolyhedronTable,
    axes_from_directions,
    random_rotations,
    shape_spec,
    variant_frames,
)
from morphogen.models.tessellation import Tessellation
from morphogen.models.transformed import _distance, parent_grains
from morphogen.orientations import OrientationDistribution, matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

SITES = ("bulk", "faces", "edges", "vertices")
VOID, GRAIN, PRECIPITATE, FILM = 0, 1, 2, 3
#: Points processed at once
_CHUNK = 1 << 19


@dataclass(frozen=True)
class Population:
    """A population of defects (see :mod:`morphogen.models.defects`)."""

    kind: str
    site: str = "bulk"
    diameter: Distribution = field(default_factory=lambda: Constant(1.0))
    fraction: float | None = None
    number_density: float | None = None
    shape: str = "sphere"
    aspect_ratio: float | None = None
    orientation: str = "random"
    dihedral_angle: float = 180.0
    pfz: float = 0.0
    thickness: float = 0.0
    normal: tuple | None = None
    angle: float = 90.0

    @classmethod
    def from_config(cls, cfg: dict, name: str) -> Population:
        if not isinstance(cfg, dict) or "kind" not in cfg:
            raise ValueError(
                f"{name}: a mapping with a 'kind' (pores, precipitates, films, cracks)"
            )
        cfg = dict(cfg)
        kind = str(cfg.pop("kind"))
        if kind not in ("pores", "precipitates", "films", "cracks"):
            raise ValueError(f"{name}.kind: pores, precipitates, films or cracks, got {kind!r}")
        allowed = (
            {
                "site",
                "diameter",
                "fraction",
                "number_density",
                "shape",
                "aspect_ratio",
                "orientation",
                "dihedral_angle",
                "pfz",
            }
            if kind in ("pores", "precipitates")
            else {"fraction", "thickness", "normal", "angle"}
        )
        unknown = sorted(set(cfg) - allowed)
        if unknown:
            raise ValueError(f"{name}: unknown keys {unknown} for {kind}")
        if "diameter" in cfg:
            cfg["diameter"] = distribution_from_config(cfg["diameter"], f"{name}.diameter")
        if "normal" in cfg and cfg["normal"] is not None:
            cfg["normal"] = tuple(float(v) for v in cfg["normal"])
        out = cls(kind, **cfg)
        out.check(name)
        return out

    def check(self, name: str) -> None:
        if self.kind in ("pores", "precipitates"):
            if self.site not in SITES:
                raise ValueError(f"{name}.site: one of {', '.join(SITES)}, got {self.site!r}")
            if (self.fraction is None) == (self.number_density is None):
                raise ValueError(f"{name}: give exactly one of fraction and number_density")
            if not 0.0 < self.dihedral_angle <= 180.0:
                raise ValueError(f"{name}.dihedral_angle: in (0, 180] degrees")
            if self.pfz < 0:
                raise ValueError(f"{name}.pfz: non-negative")
            shape_spec(self.shape, aspect_ratio=self.aspect_ratio)
        else:
            if self.fraction is None or not 0.0 < self.fraction <= 1.0:
                raise ValueError(
                    f"{name}.fraction: the fraction of the area of the boundaries, in (0, 1]"
                )
            if not self.thickness > 0:
                raise ValueError(f"{name}.thickness: positive")

    def to_config(self) -> dict:
        out = {"kind": self.kind}
        if self.kind in ("pores", "precipitates"):
            out.update(
                site=self.site,
                diameter=self.diameter.to_config(),
                shape=self.shape,
                orientation=self.orientation,
                dihedral_angle=self.dihedral_angle,
                pfz=self.pfz,
            )
            if self.aspect_ratio is not None:
                out["aspect_ratio"] = self.aspect_ratio
            if self.fraction is not None:
                out["fraction"] = self.fraction
            else:
                out["number_density"] = self.number_density
        else:
            out.update(fraction=self.fraction, thickness=self.thickness, angle=self.angle)
            if self.normal is not None:
                out["normal"] = list(self.normal)
        return out


def nearest_faces(
    tess: Tessellation, points, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cell of each point, the distance to the nearest face of its cell shared with another
    and that other cell (``-1`` beyond ``reach``)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    cell = tess.cell_of(pts)
    n = tess.n_cells
    out = np.full(len(pts), np.inf)
    other = np.full(len(pts), -1, dtype=np.int64)
    if n < 2:
        return cell, out, other
    tree = tess._get_tree()
    lengths = tess.domain.lengths
    k = min(n, 16)
    q = tess._lift(pts)
    if tess.weights is not None:
        q = np.hstack([q, np.zeros((len(q), 1))])
    dist, idx = tree.query(q, k=k)
    v = tess.germs[idx] - pts[:, None, :]
    if tess.domain.periodic:
        v -= lengths * np.round(v / lengths)
    gap = np.linalg.norm(v[:, 1:] - v[:, :1], axis=2)
    d = (dist[:, 1:] ** 2 - dist[:, :1] ** 2) / (2.0 * np.maximum(gap, 1e-300))
    j = np.argmin(d, axis=1)
    out = d[np.arange(len(pts)), j]
    other = idx[np.arange(len(pts)), j + 1]
    other = np.where(out <= reach, other, -1)
    return cell, out, other


@register_kind
class DefectivePolycrystal(Microstructure):
    """A polycrystal (a tessellation) with particles (pores, precipitates), films and cracks
    on chosen boundaries (see :mod:`morphogen.models.defects`)."""

    kind = "defective_polycrystal"
    pointwise = True
    has_labels = True

    def __init__(
        self,
        domain: Domain,
        grains: Tessellation,
        particles: ParticleStructure,
        film_pairs,
        film_thickness: float,
        crack_pairs,
        crack_thickness: float,
        particle_orientations=None,
        **kwargs,
    ) -> None:
        super().__init__(domain, **kwargs)
        self.grains = grains
        self.particles = particles
        self.film_pairs = sorted(
            {
                tuple(sorted(map(int, p)))
                for p in np.asarray(film_pairs, dtype=np.int64).reshape(-1, 2)
            }
        )
        self.crack_pairs = sorted(
            {
                tuple(sorted(map(int, p)))
                for p in np.asarray(crack_pairs, dtype=np.int64).reshape(-1, 2)
            }
        )
        n_cells = grains.n_cells
        self._film_keys = np.array([a * n_cells + b for a, b in self.film_pairs], dtype=np.int64)
        self._crack_keys = np.array([a * n_cells + b for a, b in self.crack_pairs], dtype=np.int64)
        self.film_thickness = float(film_thickness)
        self.crack_thickness = float(crack_thickness)
        n = grains.n_cells
        m = particles.n_bodies
        self._particle_orientations = (
            np.zeros((m, 3))
            if particle_orientations is None
            else np.asarray(particle_orientations, float).reshape(m, 3)
        )
        self._grain_orientations = (
            np.zeros((n, 3)) if grains.orientations is None else grains.orientations
        )

    @property
    def n_grains(self) -> int:
        return self.grains.n_cells

    @property
    def n_particles(self) -> int:
        return self.particles.n_bodies

    @property
    def film_label(self) -> int:
        return self.n_grains + self.n_particles

    @property
    def crack_label(self) -> int:
        return self.film_label + 1

    @property
    def cell_phases(self) -> np.ndarray:
        return np.concatenate(
            [np.full(self.n_grains, GRAIN), self.particles.bodies.phases, [FILM, VOID]]
        ).astype(np.uint8)

    @property
    def orientations(self) -> np.ndarray:
        return np.concatenate(
            [self._grain_orientations, self._particle_orientations, np.zeros((2, 3))]
        )

    def implicit_phases(self) -> list[int]:
        phases = {GRAIN} | {int(p) for p in self.particles.bodies.phases}
        if self.film_pairs:
            phases.add(FILM)
        if self.crack_pairs:
            phases.add(VOID)
        return sorted(phases)

    def label_of(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._labels(pts[start : start + _CHUNK])
        return out

    def _labels(self, pts) -> np.ndarray:
        reach = 0.5 * max(self.film_thickness, self.crack_thickness)
        if self.film_pairs or self.crack_pairs:
            cell, d, other = nearest_faces(self.grains, pts, reach)
            out = cell.astype(np.int64)
            near = other >= 0
            key = np.minimum(cell, other) * self.n_grains + np.maximum(cell, other)
            film = near & np.isin(key, self._film_keys) & (d < 0.5 * self.film_thickness)
            crack = near & np.isin(key, self._crack_keys) & (d < 0.5 * self.crack_thickness)
            out[film] = self.film_label
            out[crack] = self.crack_label
        else:
            out = self.grains.cell_of(pts).astype(np.int64)
        if self.n_particles:
            _, _, holder = self.particles._point_values(pts, 0.0)
            inside = holder >= 0
            out[inside] = self.n_grains + holder[inside]
        return out

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point (uint8): that of its label."""
        return self.cell_phases[self.label_of(points)]

    phase_at = phases_at

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == GRAIN

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if not (self.film_pairs or self.crack_pairs):  # the cells, then the particles over them
            data = self.grains.labels(grid=grid).data.astype(np.int32)
            if self.n_particles:
                over = self.particles.labels(grid=grid).data
                inside = over < self.n_particles
                data[inside] = self.n_grains + over[inside]
            return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())
        nx, ny, nz = grid.shape
        data = np.empty(grid.shape, dtype=np.int32)
        step = max(1, _CHUNK // (nx * ny))
        for k0 in range(0, nz, step):
            k1 = min(nz, k0 + step)
            data[:, :, k0:k1] = self.label_of(grid.center_points(k0, k1)).reshape(nx, ny, -1)
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        phases = self.cell_phases
        if ss == 1:
            data = phases[self.labels(grid=grid).data]
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (phases[self.labels(grid=fine).data] == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The signed distances of the voxels of a phase to those of the others (half a voxel
        at the interfaces), clipped to four voxels."""
        from morphogen.models.implicit import band_of

        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(
                f"phase {phase}: the phases of this structure are {self.implicit_phases()}"
            )
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        band = band_of(grid)
        image = self.voxelize(grid=grid).data == phase
        spacing = np.asarray(grid.spacing, dtype=float)
        mode = "wrap" if self.domain.periodic else "nearest"
        inside = _distance(image, spacing, mode, band)
        outside = _distance(~image, spacing, mode, band)
        h = 0.5 * float(spacing.min())
        data = np.where(image, -(inside - h), outside - h).astype(np.float32)
        np.clip(data, -band, band, out=data)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        return self.phase_level_set(GRAIN, shape, voxel_size=voxel_size, grid=grid)

    def summary(self) -> dict:
        out = {
            "n_grains": self.n_grains,
            "n_particles": self.n_particles,
            "film_faces": len(self.film_pairs),
            "crack_faces": len(self.crack_pairs),
        }
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        return {
            "grains": self.grains._geometry(),
            "particles": self.particles._geometry(),
            "film_pairs": [list(p) for p in self.film_pairs],
            "film_thickness": self.film_thickness,
            "crack_pairs": [list(p) for p in self.crack_pairs],
            "crack_thickness": self.crack_thickness,
            "particle_orientations": self._particle_orientations.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        meta = (kwargs.get("metadata") or {}).get("grains")
        grains = Tessellation._from_geometry(domain, geometry["grains"], metadata=meta)
        particles = ParticleStructure._from_geometry(domain, geometry["particles"])
        return cls(
            domain,
            grains,
            particles,
            geometry["film_pairs"],
            geometry["film_thickness"],
            geometry["crack_pairs"],
            geometry["crack_thickness"],
            geometry.get("particle_orientations"),
            **kwargs,
        )


# -- the sites of a tessellation --------------------------------------------------------------


@dataclass
class _Sites:
    """The boundaries of a tessellation in its box: its faces between two cells (the loops of
    their vertices, their cells, areas and unit normals), its triple lines and its quadruple
    points."""

    vertices: np.ndarray
    faces: list
    face_cells: np.ndarray
    areas: np.ndarray
    normals: np.ndarray
    edges: np.ndarray
    corners: np.ndarray

    @classmethod
    def of(cls, tess: Tessellation) -> _Sites:
        cx = tess.cell_complex(whole=False)
        verts = np.asarray(cx.vertices, dtype=float)
        pieces = np.asarray(cx.facet_pieces)
        box = np.asarray(cx.facet_box)
        cells = np.asarray(cx.piece_cell)
        faces, face_cells = [], []
        for f, loop in enumerate(cx.facets):
            if box[f] != 0 or pieces[f, 1] < 0:
                continue
            a, b = cells[pieces[f, 0]], cells[pieces[f, 1]]
            if a == b:
                continue
            faces.append(np.asarray(loop))
            face_cells.append((min(a, b), max(a, b)))
        area_vec = (
            np.array(
                [
                    0.5 * np.cross(verts[lp], np.roll(verts[lp], -1, axis=0)).sum(axis=0)
                    for lp in faces
                ]
            )
            if faces
            else np.zeros((0, 3))
        )
        areas = np.linalg.norm(area_vec, axis=1)
        normals = area_vec / np.maximum(areas, 1e-300)[:, None]
        # the triple lines: the edges of three faces or more
        count: dict = {}
        for lp in faces:
            for i in range(len(lp)):
                e = (int(min(lp[i], lp[(i + 1) % len(lp)])), int(max(lp[i], lp[(i + 1) % len(lp)])))
                count[e] = count.get(e, 0) + 1
        edges = np.array([e for e, c in count.items() if c >= 3], dtype=np.int64).reshape(-1, 2)
        # the quadruple points: the vertices of six faces or more
        seen = np.zeros(len(verts), dtype=np.int64)
        for lp in faces:
            seen[np.unique(lp)] += 1
        corners = np.flatnonzero(seen >= 6)
        return cls(
            verts,
            faces,
            np.asarray(face_cells, dtype=np.int64).reshape(-1, 2),
            areas,
            normals,
            edges,
            corners,
        )

    def on_faces(self, rng, k: int, faces=None) -> tuple[np.ndarray, np.ndarray]:
        """Points uniform over the area of faces (all, or the given ones) and their normals."""
        pool = np.arange(len(self.faces)) if faces is None else np.asarray(faces)
        if not len(pool):
            return np.zeros((0, 3)), np.zeros((0, 3))
        w = self.areas[pool] / self.areas[pool].sum()
        pick = pool[rng.choice(len(pool), size=k, p=w)]
        out = np.empty((k, 3))
        for i, f in enumerate(pick):
            lp = self.faces[f]
            p = self.vertices[lp]
            c = p.mean(axis=0)
            q = np.roll(p, -1, axis=0)
            tri = 0.5 * np.linalg.norm(np.cross(p - c, q - c), axis=1)
            t = rng.choice(len(tri), p=tri / tri.sum())
            u, v = rng.random(2)
            if u + v > 1:
                u, v = 1 - u, 1 - v
            out[i] = c + u * (p[t] - c) + v * (q[t] - c)
        return out, self.normals[pick]

    def on_edges(self, rng, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Points uniform over the lengths of the triple lines and their directions."""
        if not len(self.edges):
            return np.zeros((0, 3)), np.zeros((0, 3))
        a, b = self.vertices[self.edges[:, 0]], self.vertices[self.edges[:, 1]]
        length = np.linalg.norm(b - a, axis=1)
        pick = rng.choice(len(length), size=k, p=length / length.sum())
        t = rng.random(k)[:, None]
        d = (b - a)[pick] / length[pick, None]
        return a[pick] + t * (b - a)[pick], d

    def at_vertices(self, rng, k: int) -> np.ndarray:
        if not len(self.corners):
            return np.zeros((0, 3))
        return self.vertices[self.corners[rng.integers(0, len(self.corners), k)]]


# -- the model -------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class DefectivePolycrystalModel(Model):
    """Polycrystals with defects (see :mod:`morphogen.models.defects`): grains of a law of
    sizes, pores and precipitates in them, on their faces, triple lines and quadruple points,
    zones free of precipitates, and films and cracks on chosen boundaries."""

    name = "defective_polycrystal"
    family = "Metallic alloys"
    phases: ClassVar[dict[int, str]] = {
        VOID: "voids",
        GRAIN: "grains",
        PRECIPITATE: "precipitates",
        FILM: "films",
    }
    has_level_set: ClassVar[bool] = False
    count_label = "grains"

    grain_size: Distribution = param(
        Constant(20.0),
        doc="The equivalent diameter of the grains (a number or a law)",
        kind="distribution",
        unit="length",
    )
    texture: OrientationDistribution | None = param(
        None, doc="The texture of the grains (default uniform)", kind="orientation"
    )
    defects: tuple = param(
        (),
        doc="The populations of defects: mappings of kind (pores, precipitates, films, cracks) "
        "and their parameters (site, diameter, fraction or number_density, shape, "
        "aspect_ratio, orientation, dihedral_angle, pfz; films and cracks: fraction of the "
        "boundaries, thickness, normal, angle)",
        kind="json",
    )

    def _validate(self) -> None:
        self.populations()

    def populations(self) -> list[Population]:
        out = []
        for k, cfg in enumerate(self.defects):
            out.append(Population.from_config(_thaw(cfg), f"defects[{k}]"))
        return out

    def active_phases(self) -> dict[int, str]:
        out = {GRAIN: "grains"}
        for pop in self.populations():
            if pop.kind in ("pores", "cracks"):
                out[VOID] = "voids"
            elif pop.kind == "precipitates":
                out[PRECIPITATE] = "precipitates"
            else:
                out[FILM] = "films"
        return dict(sorted(out.items()))

    def expected_count(self, domain: Domain) -> float:
        return domain.volume / (math.pi * self.grain_size.moment(3) / 6.0)

    def generate(self, domain: Domain, seed: SeedLike = None) -> DefectivePolycrystal:
        rng, seed_info = make_rng(seed)
        grains, g = parent_grains(domain, self.grain_size, rng, self.texture)
        grains.orientations = matrix_to_euler(g)
        sites = _Sites.of(grains)
        pops = self.populations()
        bodies, orient, summary = self._particles(rng, domain, grains, g, sites, pops)
        film_pairs, crack_pairs = [], []
        film_t = crack_t = 0.0
        for k, pop in enumerate(pops):
            if pop.kind not in ("films", "cracks"):
                continue
            chosen = _choose_faces(rng, sites, pop)
            pairs = [tuple(int(c) for c in sites.face_cells[f]) for f in chosen]
            summary[f"defects[{k}]_faces"] = len(pairs)
            if pop.kind == "films":
                film_pairs += pairs
                film_t = max(film_t, pop.thickness)
            else:
                crack_pairs += pairs
                crack_t = max(crack_t, pop.thickness)
        particles = ParticleStructure(domain, bodies)
        return DefectivePolycrystal(
            domain,
            grains,
            particles,
            film_pairs,
            film_t,
            crack_pairs,
            crack_t,
            orient,
            model=self,
            seed=seed_info,
            metadata={"grains": grains.metadata, "summary": summary},
        )

    def _particles(self, rng, domain, grains, g, sites: _Sites, pops) -> tuple:
        """The particles of the populations: candidates on their sites, kept in turn when they
        overlap none of those kept."""
        box = np.asarray(domain.lengths, dtype=float)
        lower = np.asarray(domain.lower, dtype=float)
        periodic = bool(domain.periodic)
        kept: list[Bodies] = []
        orientations: list[np.ndarray] = []
        summary: dict = {}
        polys = sorted(
            {p.shape for p in pops if p.kind in ("pores", "precipitates") and p.shape in POLYHEDRA}
        )
        table = (
            PolyhedronTable.build([POLYHEDRA[n] for n in polys], polys)
            if polys
            else PolyhedronTable()
        )
        for k, pop in enumerate(pops):
            if pop.kind not in ("pores", "precipitates"):
                continue
            mean_v = math.pi * pop.diameter.moment(3) / 6.0
            n_want = (
                round(pop.fraction * domain.volume / mean_v)
                if pop.fraction is not None
                else round(pop.number_density * domain.volume)
            )
            if n_want <= 0:
                continue
            cand = self._candidates(
                rng, pop, grains, g, sites, 4 * n_want + 16, lower, box, table, polys
            )
            if cand is None:
                continue
            bodies, crystals = cand
            phase = VOID if pop.kind == "pores" else PRECIPITATE
            bodies.phases[:] = phase
            accepted = _accept(rng, kept, bodies, box, lower, periodic, n_want)
            kept.append(bodies.subset(accepted))
            orientations.append(crystals[accepted])
            summary[f"defects[{k}]_particles"] = int(accepted.sum())
            if accepted.sum() < n_want:
                summary[f"defects[{k}]_missing"] = int(n_want - accepted.sum())
        bodies = Bodies.concatenate(kept) if kept else Bodies.empty(table)
        if kept:
            bodies.table = table
        orient = np.concatenate(orientations) if orientations else np.zeros((0, 3))
        return bodies, orient, summary

    @staticmethod
    def _candidates(
        rng, pop: Population, grains, g, sites: _Sites, k: int, lower, box, table, polys
    ) -> tuple[Bodies, np.ndarray] | None:
        """Candidate particles of a population: their bodies (on their sites, turned) and the
        Bunge angles of their crystals."""
        d = pop.diameter.sample(rng, k)
        if pop.site == "faces":
            ratio = math.tan(math.radians(pop.dihedral_angle) / 4.0)
            if ratio >= 1.0 - 1e-12:
                spec = shape_spec("sphere")
            else:
                spec = shape_spec("lens", aspect_ratio=ratio)
            pts, normals = sites.on_faces(rng, k)
            if not len(pts):
                return None
            axes = axes_from_directions(normals, rng)
        elif pop.site == "edges":
            spec = (
                shape_spec("needle", aspect_ratio=pop.aspect_ratio or 3.0)
                if (pop.aspect_ratio or 3.0) > 1.0
                else shape_spec("sphere")
            )
            pts, dirs = sites.on_edges(rng, k)
            if not len(pts):
                return None
            axes = axes_from_directions(dirs, rng)
        elif pop.site == "vertices":
            spec = shape_spec("sphere")
            pts = sites.at_vertices(rng, k)
            if not len(pts):
                return None
            axes = random_rotations(rng, k)
        else:
            spec = shape_spec(pop.shape, aspect_ratio=pop.aspect_ratio)
            pts = lower + rng.random((k, 3)) * box
            if pop.pfz > 0:  # the zones free of precipitates along the boundaries
                depth = grains.boundary_distance(pts, pop.pfz)
                pts = pts[depth >= pop.pfz]
            cell = grains.cell_of(pts)
            if pop.orientation == "random":
                axes = random_rotations(rng, len(pts))
            elif pop.orientation == "aligned":
                axes = np.transpose(g[cell], (0, 2, 1))
            else:
                frames = variant_frames(pop.orientation)
                pick = rng.integers(0, len(frames), len(pts))
                axes = np.einsum("nji,njk->nik", g[cell], frames[pick])
        k = len(pts)
        d = d[:k]
        params = spec.params(d)
        poly = polys.index(spec.polyhedron) if spec.polyhedron is not None else -1
        bodies = Bodies.single(pts, axes, np.ones(k), spec.code, params, poly, table)
        crystals = matrix_to_euler(np.transpose(axes, (0, 2, 1)))
        return bodies, crystals

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The volume fractions asked of the particles, and the lens of each population on the
        faces: its thickness over its diameter ``tan(ψ/4)`` and its volume over that of the
        sphere of its rim, ``(1 - cos(ψ/2))² (2 + cos(ψ/2)) / 2 / sin³(ψ/2)``."""
        out: dict[str, float] = {}
        for k, pop in enumerate(self.populations()):
            if pop.kind in ("pores", "precipitates") and pop.fraction is not None:
                out[f"defects[{k}]_fraction"] = pop.fraction
            if pop.kind in ("pores", "precipitates") and pop.site == "faces":
                half = math.radians(pop.dihedral_angle) / 2.0
                out[f"defects[{k}]_lens_aspect"] = math.tan(half / 2.0)
                c = math.cos(half)
                out[f"defects[{k}]_lens_volume_ratio"] = (
                    (1.0 - c) ** 2 * (2.0 + c) / 2.0 / math.sin(half) ** 3
                )
        return out


def _thaw(cfg):
    """A mapping of a configuration kept as frozen tuples (json parameters) back to a dict."""
    if isinstance(cfg, dict):
        return {k: _thaw(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [_thaw(v) for v in cfg]
    return cfg


def _choose_faces(rng, sites: _Sites, pop: Population) -> np.ndarray:
    """Boundaries between two grains drawn at random (among those whose normal is within the
    angle of a direction) until they cover the fraction of the area of all the boundaries:
    the facets of the chosen pairs of grains (a boundary cut by the faces of the box is
    several facets of one pair)."""
    pairs, inverse = np.unique(sites.face_cells, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    area = np.bincount(inverse, sites.areas, minlength=len(pairs))
    first = np.zeros(len(pairs), dtype=np.int64)
    first[inverse[::-1]] = np.arange(len(inverse))[::-1]
    pool = np.arange(len(pairs))
    if pop.normal is not None:
        n = np.asarray(pop.normal, dtype=float)
        n /= np.linalg.norm(n)
        cos = np.abs(sites.normals[first] @ n)
        pool = pool[cos >= math.cos(math.radians(pop.angle))]
    target = pop.fraction * float(area.sum())
    order = rng.permutation(pool)
    cum = np.cumsum(area[order])
    k = min(len(order), int(np.searchsorted(cum, target)) + 1)
    if k and k <= len(order) and k > 1 and abs(cum[k - 2] - target) < abs(cum[k - 1] - target):
        k -= 1  # the number of boundaries whose area comes closest to the target
    chosen = order[:k]
    return np.flatnonzero(np.isin(inverse, chosen))


def _accept(
    rng, kept: list[Bodies], bodies: Bodies, box, lower, periodic: bool, wanted: int
) -> np.ndarray:
    """The candidates kept, in a random order, when they overlap none of those kept before."""
    from morphogen.models.particles import _cells

    allb = Bodies.concatenate([*kept, bodies]) if kept else bodies
    allb.table = bodies.table
    n0 = len(allb) - len(bodies)
    pos = allb.centers - lower
    if periodic:
        pos = np.mod(pos, box)
    brad = allb.body_radii()
    reach = 2.0 * float(brad.max()) if len(brad) else 1.0
    nc, h = _cells(box, reach, periodic)
    head = np.full(int(np.prod(nc)), -1, dtype=np.int64)
    nxt = np.full(len(allb), -1, dtype=np.int64)
    accepted = np.zeros(len(allb), dtype=np.bool_)
    pos = np.ascontiguousarray(pos)
    if n0:  # the bodies kept before: in the cells
        accepted[:n0] = True
        K._build_cells(pos, n0, np.zeros(3), h, nc, periodic, head, nxt)
    order = n0 + rng.permutation(len(bodies))
    K.accept_bodies(
        pos,
        allb.rotations,
        brad,
        *allb.kernel_args(),
        box,
        periodic,
        np.zeros(3),
        h,
        nc,
        head,
        nxt,
        0.0,
        order,
        accepted,
        wanted,
        *allb.table.kernel_args()[:3],
    )
    return accepted[n0:]
