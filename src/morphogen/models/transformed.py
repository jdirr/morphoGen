"""Polycrystals transformed into finer units: the parent grains of a tessellation (the prior
austenite of steels, the prior β of titanium alloys) filled by the products of their phase
transformations, each parent with the constituent drawn for it:

* ``grain``: the parent is one grain of a phase (polygonal ferrite, primary α, retained
  austenite), of a random orientation, that of the parent or a variant of it;
* ``lamellar``: colonies of parallel lamellae of two phases (pearlite: ferrite and
  cementite; the colonies of α and β of titanium alloys): the parent divided among the germs of
  its colonies (the nearest germ of the parent, :mod:`morphogen.models.grains`), each colony
  of a normal (at random, or the habit plane of a variant of the parent), a spacing ``λ``
  (``spacing``, a law per colony) and the fraction ``f`` of its second phase: a point at
  ``s = n · (x - c) / λ + φ`` along the normal (``c`` the germ of the parent, ``φ`` a random
  phase of the colony) is of the second phase when ``|frac(s) - 1/2| < f / 2``;
* ``laths``: the hierarchy of lath martensite and bainite (Morito et al. 2003, 2006): the
  parent divided into packets (the germs of a ``packet_size``), each of the variants of one
  close-packed plane of the parent (a group of the variants of Kurdjumov–Sachs or
  Nishiyama–Wassermann, :mod:`morphogen.variants`), divided along the normal of that plane
  into blocks (widths of a law), each of one pair of variants of the group (the pair of the
  smallest disorientation), divided into sub-blocks of the two variants in turn and the
  sub-blocks into laths (widths of laws; a small scatter of the orientations of the laths);
  films of a phase between the laths (the retained austenite of martensite, the cementite of
  upper bainite) and, in the laths, platelets of carbides inclined to them (lower bainite);
* ``plates``: plates of a product on the habit planes of the parent: colonies of parallel
  plates (``sideplates``, the plates of Widmanstätten ferrite growing from the boundaries of
  the parent grains within a length of them, each colony of a variant of the habit family) or
  the plates of all the variants of the family across the whole parent (``intersecting``:
  the octahedral pattern of the kamacite of iron meteorites on the {111} of their taenite).

Each constituent may line the boundaries of its parents with a layer of a phase (the
allotriomorphs of ferrite, the grain-boundary α of titanium alloys): the points of a parent
within half its ``boundary_thickness`` of a face shared with another parent.

The labels are the units of the realization (grains, colonies and their second phase, laths,
films, plates and layers), each with its phase and its crystal orientation: the parent
orientations random or of a texture, the variants ``g = T_i g_p`` of the relationship of the
constituent. The structure is computed at any point (its phases and labels); the functions of
its phases are the signed distances of its voxel images (the many interfaces of the units do
not give exact functions at points).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen import variants as variant_tables
from morphogen.distributions import Distribution, distribution_from_config
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, register_kind
from morphogen.models.grains import nearest_of_parent
from morphogen.models.particles import family_directions, small_rotations
from morphogen.models.tessellation import Tessellation
from morphogen.orientations import euler_to_matrix, matrix_to_euler, random_orientations

KINDS = ("grain", "lamellar", "laths", "plates")
#: Points processed at once
_CHUNK = 1 << 19


def _wrap(d: np.ndarray, lengths: np.ndarray, periodic: bool) -> np.ndarray:
    return d - lengths * np.round(d / lengths) if periodic else d


@dataclass
class Constituent:
    """A product of the transformation of the parent grains (see the module): its ``kind``,
    the ``volume_fraction`` of the parents it fills, its phases and the parameters of its
    units (lengths, laws, relationships)."""

    name: str
    kind: str
    volume_fraction: float = 1.0
    phase: int = 1
    second_phase: int = 2
    orientation: str = "random"  # random, parent, or a relationship (KS, NW, Burgers)
    # lamellar and plates
    colony_size: float = 1.0
    spacing: Distribution | float = 0.2
    second_fraction: float = 0.1
    habit: str | None = None  # a family of planes of the parent, or the plane of the variant
    # laths
    packet_size: float = 1.0
    block_width: Distribution | float = 0.5
    sub_block_width: Distribution | float | None = None
    lath_width: Distribution | float | None = None
    lath_spread: float = 0.0
    film_thickness: float = 0.0
    film_phase: int = 3
    carbide_spacing: float = 0.0
    carbide_thickness: float = 0.0
    carbide_angle: float = 60.0
    carbide_phase: int = 2
    # plates
    pattern: str = "sideplates"
    plate_thickness: float = 0.1
    growth_length: float = math.inf
    # boundary layers
    boundary_thickness: float = 0.0
    boundary_phase: int = 1
    boundary_orientation: str = "random"
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"constituent {self.name}: kind one of {', '.join(KINDS)}")
        for name in ("spacing", "block_width", "sub_block_width", "lath_width"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Distribution):
                setattr(self, name, distribution_from_config(value, f"{self.name}.{name}"))


# -- the structure ---------------------------------------------------------------------------


@register_kind
class TransformedStructure(Microstructure):
    """Parent grains filled by the units of their transformation (see the module): the
    parents (a tessellation), the constituent of each, the units of the constituents
    (``tables``: arrays) and the phase and orientation of each label."""

    kind = "transformed"
    pointwise = True
    has_labels = True

    def __init__(
        self,
        domain: Domain,
        parents: Tessellation,
        constituents: list[dict],
        parent_constituent,
        tables: dict,
        label_phase,
        label_orientation,
        **kwargs,
    ) -> None:
        super().__init__(domain, **kwargs)
        self.parents = parents
        self.constituents = [dict(c) for c in constituents]
        self.parent_constituent = np.asarray(parent_constituent, dtype=np.int64)
        self.tables = {k: np.asarray(v) for k, v in tables.items()}
        self.label_phase = np.asarray(label_phase, dtype=np.uint8)
        self._orientations = np.asarray(label_orientation, dtype=float).reshape(-1, 3)
        self._trees: dict = {}

    # -- tables ---------------------------------------------------------------------------

    @property
    def n_labels(self) -> int:
        return len(self.label_phase)

    @property
    def cell_phases(self) -> np.ndarray:
        return self.label_phase

    @property
    def orientations(self) -> np.ndarray:
        """The crystal orientation of each label (Bunge angles, degrees)."""
        return self._orientations

    def implicit_phases(self) -> list[int]:
        return sorted({int(p) for p in np.unique(self.label_phase)})

    @property
    def grain_phases(self) -> tuple[int, ...]:
        """The phases of the grains whose figures show a colour per grain: those of the units
        of the constituents (ferrite, martensite, bainitic ferrite, α, plates), not those of the
        films, ribs and carbides between them."""
        return tuple(int(k) for k in self.metadata.get("grain_phases", (1,)))

    def _tree(self, key: str) -> cKDTree:
        if key not in self._trees:
            self._trees[key] = cKDTree(self.tables[key])
        return self._trees[key]

    # -- points ---------------------------------------------------------------------------

    def _local(self, pts: np.ndarray, parent: np.ndarray) -> np.ndarray:
        """The points from the germs of their parents (the nearest images)."""
        d = pts - self.parents.germs[parent]
        return _wrap(d, np.asarray(self.domain.lengths), bool(self.domain.periodic))

    def label_of(self, points) -> np.ndarray:
        """The label at each point."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(pts), dtype=np.int64)
        for start in range(0, len(pts), _CHUNK):
            out[start : start + _CHUNK] = self._labels(pts[start : start + _CHUNK])
        return out

    def _labels(self, pts: np.ndarray) -> np.ndarray:
        parent = self.parents.cell_of(pts)
        local = self._local(pts, parent)
        out = np.full(len(pts), -1, dtype=np.int64)
        cons = self.parent_constituent[parent]
        t = self.tables
        for c, spec in enumerate(self.constituents):
            m = np.flatnonzero(cons == c)
            if not len(m):
                continue
            kind = spec["kind"]
            if kind == "grain":
                out[m] = t["grain_label"][parent[m]]
            elif kind == "lamellar":
                out[m] = self._lamellar(c, local[m], parent[m])
            elif kind == "laths":
                out[m] = self._laths(c, local[m], parent[m])
            else:
                out[m] = self._plates(c, local[m], parent[m], pts[m])
            if spec.get("boundary_thickness", 0.0) > 0:
                half = 0.5 * float(spec["boundary_thickness"])
                depth = self.parents.boundary_distance(pts[m], half)
                layer = depth < half
                out[m[layer]] = t["layer_label"][parent[m[layer]]]
        return out

    def _lamellar(self, c: int, local, parent) -> np.ndarray:
        t = self.tables
        key = f"c{c}_colony"
        colony = nearest_of_parent(self._tree(key), t[f"{key}_parent"], local, parent)
        s = np.einsum("ij,ij->i", local, t[f"{key}_normal"][colony]) / t[f"{key}_spacing"][colony]
        s += t[f"{key}_phase"][colony]
        frac = s - np.floor(s)
        second = np.abs(frac - 0.5) < 0.5 * t[f"{key}_second"][colony]
        return np.where(second, t[f"{key}_label2"][colony], t[f"{key}_label"][colony])

    def _laths(self, c: int, local, parent) -> np.ndarray:
        t = self.tables
        key = f"c{c}_packet"
        packet = nearest_of_parent(self._tree(key), t[f"{key}_parent"], local, parent)
        s = np.einsum("ij,ij->i", local, t[f"{key}_normal"][packet])
        base = t[f"{key}_base"][packet]
        edges = t[f"c{c}_edges"]
        k = np.searchsorted(edges, s + base, side="right") - 1
        k = np.clip(k, t[f"{key}_first"][packet], t[f"{key}_last"][packet])
        out = t[f"c{c}_lath_label"][k].astype(np.int64)
        spec = self.constituents[c]
        if spec.get("film_thickness", 0.0) > 0:  # films between the laths
            lo = edges[k] - base
            hi = edges[np.minimum(k + 1, len(edges) - 1)] - base
            last = k == t[f"{key}_last"][packet]
            first = k == t[f"{key}_first"][packet]
            gap = np.minimum(np.where(first, np.inf, s - lo), np.where(last, np.inf, hi - s))
            film = gap < 0.5 * float(spec["film_thickness"])
            out[film] = t[f"{key}_film_label"][packet[film]]
        else:
            film = np.zeros(len(s), dtype=bool)
        if spec.get("carbide_spacing", 0.0) > 0 and spec.get("carbide_thickness", 0.0) > 0:
            u = np.einsum("ij,ij->i", local, t[f"{key}_carbide_normal"][packet])
            u = u / float(spec["carbide_spacing"]) + t[f"{key}_carbide_phase"][packet]
            frac = u - np.floor(u)
            carbide = (
                np.abs(frac - 0.5)
                < 0.5 * float(spec["carbide_thickness"]) / float(spec["carbide_spacing"])
            ) & ~film
            out[carbide] = t[f"{key}_carbide_label"][packet[carbide]]
        return out

    def _plates(self, c: int, local, parent, pts) -> np.ndarray:
        t = self.tables
        spec = self.constituents[c]
        out = t[f"c{c}_matrix_label"][parent].astype(np.int64)
        ratio = float(spec["plate_thickness"]) / float(spec["spacing_mean"])
        if spec.get("pattern", "sideplates") == "intersecting":
            normals = t[f"c{c}_family"]  # (k, 3) in the axes of the parent
            g = t[f"c{c}_parent_g"][parent]
            for f in range(len(normals)):
                n = np.einsum("nij,j->ni", np.transpose(g, (0, 2, 1)), normals[f])  # sample
                s = np.einsum("ij,ij->i", local, n) / float(spec["spacing_mean"])
                s += t[f"c{c}_family_phase"][parent, f]
                frac = s - np.floor(s)
                plate = np.abs(frac - 0.5) < 0.5 * ratio
                out[plate] = t[f"c{c}_family_label"][parent[plate], f]
            return out
        key = f"c{c}_colony"
        if math.isfinite(float(spec.get("growth_length", math.inf))):
            depth = self.parents.boundary_distance(pts, float(spec["growth_length"]))
            grown = depth < float(spec["growth_length"])
        else:
            grown = np.ones(len(pts), dtype=bool)
        idx = np.flatnonzero(grown)
        if not len(idx):
            return out
        colony = nearest_of_parent(self._tree(key), t[f"{key}_parent"], local[idx], parent[idx])
        s = np.einsum("ij,ij->i", local[idx], t[f"{key}_normal"][colony])
        s = s / t[f"{key}_spacing"][colony] + t[f"{key}_phase"][colony]
        frac = s - np.floor(s)
        plate = np.abs(frac - 0.5) < 0.5 * ratio
        out[idx[plate]] = t[f"{key}_label"][colony[plate]]
        return out

    def phases_at(self, points) -> np.ndarray:
        """The phase of each point (uint8): that of its label."""
        return self.label_phase[self.label_of(points)]

    phase_at = phases_at

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- grids ----------------------------------------------------------------------------

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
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
        if ss == 1:
            data = self.label_phase[self.labels(grid=grid).data]
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self.label_phase[self.labels(grid=fine).data] == 1).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase on a grid: the signed distance of the voxels of the phase
        to those of the others (the interfaces half a voxel from the centres on either side),
        clipped to a band of four voxels."""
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
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- description ----------------------------------------------------------------------

    def summary(self) -> dict:
        out = {"n_parents": self.parents.n_cells, "n_labels": self.n_labels}
        out.update(self.metadata.get("summary", {}))
        return out

    def _geometry(self) -> dict:
        return {
            "parents": self.parents._geometry(),
            "constituents": self.constituents,
            "parent_constituent": self.parent_constituent.tolist(),
            "tables": {k: v.tolist() for k, v in self.tables.items()},
            "label_phase": self.label_phase.tolist(),
            "label_orientation": self._orientations.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        meta = (kwargs.get("metadata") or {}).get("parents")
        parents = Tessellation._from_geometry(domain, geometry["parents"], metadata=meta)
        return cls(
            domain,
            parents,
            geometry["constituents"],
            geometry["parent_constituent"],
            geometry["tables"],
            geometry["label_phase"],
            geometry["label_orientation"],
            **kwargs,
        )


def _distance(mask: np.ndarray, spacing, mode: str, band: float) -> np.ndarray:
    """The distance of the voxel centres of ``mask`` to the nearest centre outside it."""
    if not mask.any():
        return np.zeros(mask.shape)
    if mask.all():
        return np.full(mask.shape, np.inf)
    if mode == "wrap":
        pad = [min(n, math.ceil(band / s) + 2) for n, s in zip(mask.shape, spacing, strict=True)]
        tiled = np.pad(mask, [(p, p) for p in pad], mode="wrap")
        d = ndimage.distance_transform_edt(tiled, sampling=spacing)
        return d[tuple(slice(p, p + n) for p, n in zip(pad, mask.shape, strict=True))]
    return ndimage.distance_transform_edt(mask, sampling=spacing)


# -- building a realization ------------------------------------------------------------------


class _Labels:
    """The labels of a realization being built: their phases and orientations (matrices)."""

    def __init__(self) -> None:
        self.phase: list[int] = []
        self.g: list[np.ndarray] = []

    def add(self, phase: int, g) -> int:
        self.phase.append(int(phase))
        self.g.append(np.asarray(g, dtype=float).reshape(3, 3))
        return len(self.phase) - 1

    def add_many(self, phase, g) -> np.ndarray:
        g = np.asarray(g, dtype=float).reshape(-1, 3, 3)
        start = len(self.phase)
        phases = np.broadcast_to(np.asarray(phase, dtype=int), (len(g),))
        self.phase.extend(int(p) for p in phases)
        self.g.extend(list(g))
        return np.arange(start, start + len(g))

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        g = np.asarray(self.g).reshape(-1, 3, 3)
        return np.asarray(self.phase, dtype=np.uint8), matrix_to_euler(g)


def _uniform_g(rng, n: int) -> np.ndarray:
    return euler_to_matrix(random_orientations(rng, n))


def assign_constituents(rng, volumes, fractions) -> np.ndarray:
    """The constituent of each parent so that the volumes of the parents of each come close to
    its fraction: the parents in a random order, each to the constituent furthest below its
    share of the volume assigned so far."""
    volumes = np.asarray(volumes, dtype=float)
    f = np.asarray(fractions, dtype=float)
    f = f / f.sum()
    out = np.empty(len(volumes), dtype=np.int64)
    got = np.zeros(len(f))
    for i in rng.permutation(len(volumes)):
        total = got.sum() + volumes[i]
        c = int(np.argmax(f * total - got))
        out[i] = c
        got[c] += volumes[i]
    return out


def _uniform_in_cells(
    rng, parents: Tessellation, owner_cells, size: float, extent, lengths, periodic
) -> tuple[np.ndarray, np.ndarray]:
    """Germs of the intensity of units of an equivalent diameter, uniform in the given parent
    cells (local coordinates from their germs) and their parents; at least one per cell (its
    germ)."""
    per = math.pi * float(size) ** 3 / 6.0
    out_pts, out_parent = [], []
    for cell in owner_cells:
        lo, hi = extent[cell]
        volume = float(np.prod(hi - lo))
        n = int(rng.poisson(volume / per))
        pts = lo + rng.random((n, 3)) * (hi - lo)
        if n:
            world = parents.germs[cell] + pts
            keep = parents.cell_of(world) == cell
            pts = pts[keep]
        if not len(pts):
            pts = np.zeros((1, 3))
        out_pts.append(pts)
        out_parent.append(np.full(len(pts), cell))
    if not out_pts:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    return np.concatenate(out_pts), np.concatenate(out_parent)


def cell_extents(parents: Tessellation) -> np.ndarray:
    """The box of each parent cell from its germ (``(n, 2, 3)``: lower and upper corners)."""
    from morphogen.models.nested_grains import _Cells

    verts = _Cells(parents).vertices()
    lengths = np.asarray(parents.domain.lengths, dtype=float)
    out = np.zeros((parents.n_cells, 2, 3))
    for i, v in enumerate(verts):
        if v is None:
            continue
        d = _wrap(v - parents.germs[i], lengths, bool(parents.domain.periodic))
        out[i, 0] = d.min(axis=0)
        out[i, 1] = d.max(axis=0)
    return out


def build(
    domain: Domain, parents: Tessellation, parent_g: np.ndarray, constituents, rng
) -> TransformedStructure:
    """A realization of the constituents (``Constituent``) in parent grains of orientations
    ``parent_g`` (matrices)."""
    lengths = np.asarray(domain.lengths, dtype=float)
    periodic = bool(domain.periodic)
    n = parents.n_cells
    cx = parents.cell_complex(whole=periodic)
    volumes = np.bincount(np.asarray(cx.piece_cell), cx.piece_volumes(), minlength=n)
    which = assign_constituents(rng, volumes, [c.volume_fraction for c in constituents])
    extent = cell_extents(parents)
    labels = _Labels()
    tables: dict[str, np.ndarray] = {}
    grain_label = np.full(n, -1, dtype=np.int64)
    layer_label = np.full(n, -1, dtype=np.int64)
    specs = []
    summary: dict = {}
    for c, spec in enumerate(constituents):
        cells = np.flatnonzero(which == c)
        summary[f"{spec.name}_parents"] = len(cells)
        relation = spec.orientation if spec.orientation in variant_tables.RELATIONSHIPS else None
        T = planes = None
        if relation is not None:
            T, planes = variant_tables.variants(relation)
        d = {"name": spec.name, "kind": spec.kind}
        if spec.kind == "grain":
            for cell in cells:
                g = _orientation_of(rng, spec.orientation, parent_g[cell], T)
                grain_label[cell] = labels.add(spec.phase, g)
        elif spec.kind == "lamellar":
            _build_lamellar(
                rng,
                c,
                spec,
                parents,
                cells,
                extent,
                parent_g,
                T,
                planes,
                labels,
                tables,
                lengths,
                periodic,
            )
        elif spec.kind == "laths":
            _build_laths(
                rng,
                c,
                spec,
                parents,
                cells,
                extent,
                parent_g,
                relation,
                labels,
                tables,
                lengths,
                periodic,
            )
            d.update(
                film_thickness=float(spec.film_thickness),
                carbide_spacing=float(spec.carbide_spacing),
                carbide_thickness=float(spec.carbide_thickness),
            )
        else:
            _build_plates(
                rng,
                c,
                spec,
                parents,
                cells,
                extent,
                parent_g,
                T,
                planes,
                labels,
                tables,
                lengths,
                periodic,
            )
            d.update(
                pattern=spec.pattern,
                plate_thickness=float(spec.plate_thickness),
                spacing_mean=float(spec.spacing.mean()),
                growth_length=float(spec.growth_length),
            )
        if spec.boundary_thickness > 0:
            for cell in cells:
                g = _orientation_of(rng, spec.boundary_orientation, parent_g[cell], T)
                layer_label[cell] = labels.add(spec.boundary_phase, g)
            d["boundary_thickness"] = float(spec.boundary_thickness)
        specs.append(d)
    tables["grain_label"] = grain_label
    tables["layer_label"] = layer_label
    phase, euler = labels.tables()
    grain_phases = sorted({int(c.phase) for c in constituents})
    return TransformedStructure(
        domain,
        parents,
        specs,
        which,
        tables,
        phase,
        euler,
        metadata={"parents": parents.metadata, "summary": summary, "grain_phases": grain_phases},
    )


def _orientation_of(rng, rule: str, g_parent, T, k: int | None = None) -> np.ndarray:
    """A crystal: at random, that of the parent, or a variant ``k`` (at random without it) of
    the relationship of the transforms ``T``."""
    if rule == "parent":
        return g_parent
    if T is not None and rule in variant_tables.RELATIONSHIPS:
        i = int(rng.integers(0, len(T))) if k is None else int(k)
        return T[i] @ g_parent
    return _uniform_g(rng, 1)[0]


def _habit_normals(spec, T, planes, g_parent) -> np.ndarray:
    """The normals (sample) of the habit plane of each variant: the parent plane of its
    relationship, or the plane of the family ``habit`` nearest it."""
    if planes is None:
        if spec.habit is None:
            raise ValueError(f"{spec.name}: a habit plane family or a relationship")
        fam = family_directions(spec.habit)
        return fam @ g_parent  # rows: the normals in the sample (gᵀ n)
    normals = np.asarray(planes, dtype=float)
    if spec.habit is not None:
        fam = family_directions(spec.habit)
        cos = np.abs(normals @ fam.T)
        normals = fam[np.argmax(cos, axis=1)]
    return normals @ g_parent


def _build_lamellar(
    rng, c, spec, parents, cells, extent, parent_g, T, planes, labels, tables, lengths, periodic
) -> None:
    key = f"c{c}_colony"
    pts, owner = _uniform_in_cells(rng, parents, cells, spec.colony_size, extent, lengths, periodic)
    m = len(pts)
    normal = np.empty((m, 3))
    lab1 = np.empty(m, dtype=np.int64)
    lab2 = np.empty(m, dtype=np.int64)
    for i in range(m):
        gp = parent_g[owner[i]]
        if T is not None:  # a variant of the parent: its habit plane, its crystal
            k = int(rng.integers(0, len(T)))
            normal[i] = _habit_normals(spec, T, planes, gp)[k]
            g1 = T[k] @ gp
            g2 = gp  # the second phase keeps the parent (the β of titanium alloys)
        else:
            v = rng.normal(size=3)
            normal[i] = v / np.linalg.norm(v)
            g1 = _uniform_g(rng, 1)[0] if spec.orientation == "random" else gp
            g2 = g1
        lab1[i] = labels.add(spec.phase, g1)
        lab2[i] = labels.add(spec.second_phase, g2)
    tables[key] = pts
    tables[f"{key}_parent"] = owner
    tables[f"{key}_normal"] = normal
    tables[f"{key}_spacing"] = spec.spacing.sample(rng, m) if m else np.zeros(0)
    tables[f"{key}_phase"] = rng.random(m)
    tables[f"{key}_second"] = np.full(m, float(spec.second_fraction))
    tables[f"{key}_label"] = lab1
    tables[f"{key}_label2"] = lab2


def _build_laths(
    rng, c, spec, parents, cells, extent, parent_g, relation, labels, tables, lengths, periodic
) -> None:
    key = f"c{c}_packet"
    T, planes = variant_tables.variants(relation or "KS")
    groups = variant_tables.plane_groups(planes)
    pairs = variant_tables.variant_pairs(relation or "KS")
    pts, owner = _uniform_in_cells(rng, parents, cells, spec.packet_size, extent, lengths, periodic)
    m = len(pts)
    normal = np.empty((m, 3))
    base = np.empty(m)
    first = np.empty(m, dtype=np.int64)
    last = np.empty(m, dtype=np.int64)
    film = np.full(m, -1, dtype=np.int64)
    carbide = np.full(m, -1, dtype=np.int64)
    carbide_normal = np.zeros((m, 3))
    edges, lath_label = [], []
    big = 0.0
    sub_law = spec.sub_block_width
    lath_law = spec.lath_width
    offset = 0.0
    for i in range(m):
        cell = owner[i]
        gp = parent_g[cell]
        group = int(rng.integers(0, groups.max() + 1))
        members = np.flatnonzero(groups == group)
        n_sample = planes[members[0]] @ gp  # the close-packed plane of the packet (sample)
        normal[i] = n_sample
        lo, hi = extent[cell]
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        )
        proj = corners @ n_sample
        s0, s1 = float(proj.min()), float(proj.max())
        my_pairs = [p for p in pairs if groups[p[0]] == group] or [(members[0], members[0])]
        base[i] = offset - s0
        first[i] = len(edges)
        s = s0
        previous = None
        while s < s1:  # blocks across the extent of the packet along its normal
            wb = float(spec.block_width.sample(rng, 1)[0])
            choices = [p for p in range(len(my_pairs)) if p != previous] or [0]
            which = int(rng.choice(choices))
            previous = which
            pair = my_pairs[which]
            block_end = min(s + wb, s1)
            turn = 0
            while s < block_end:
                ws = float(sub_law.sample(rng, 1)[0]) if sub_law is not None else block_end - s
                sub_end = min(s + ws, block_end)
                variant = pair[turn % 2]
                g_v = T[variant] @ gp
                while s < sub_end:
                    wl = float(lath_law.sample(rng, 1)[0]) if lath_law is not None else sub_end - s
                    end = min(s + wl, sub_end)
                    g_l = (
                        small_rotations(rng, 1, spec.lath_spread)[0] @ g_v
                        if spec.lath_spread > 0
                        else g_v
                    )
                    edges.append(offset + (s - s0))
                    lath_label.append(labels.add(spec.phase, g_l))
                    s = end
                turn += 1
        last[i] = len(edges) - 1
        offset += (s - s0) + 1.0
        big = max(big, offset)
        if spec.film_thickness > 0:
            film[i] = labels.add(spec.film_phase, gp)  # retained austenite: the parent crystal
        if spec.carbide_spacing > 0 and spec.carbide_thickness > 0:
            # carbides inclined to the laths: a normal at the angle of them about an axis of
            # the plane of the packet
            axis = np.cross(n_sample, rng.normal(size=3))
            axis /= np.linalg.norm(axis)
            a = math.radians(spec.carbide_angle)
            carbide_normal[i] = math.cos(a) * n_sample + math.sin(a) * np.cross(axis, n_sample)
            carbide[i] = labels.add(spec.carbide_phase, _uniform_g(rng, 1)[0])
    tables[key] = pts
    tables[f"{key}_parent"] = owner
    tables[f"{key}_normal"] = normal
    tables[f"{key}_base"] = base
    tables[f"{key}_first"] = first
    tables[f"{key}_last"] = last
    tables[f"{key}_film_label"] = film
    tables[f"{key}_carbide_label"] = carbide
    tables[f"{key}_carbide_normal"] = carbide_normal
    tables[f"{key}_carbide_phase"] = rng.random(m)
    tables[f"c{c}_edges"] = np.asarray(edges, dtype=float)
    tables[f"c{c}_lath_label"] = np.asarray(lath_label, dtype=np.int64)


def _build_plates(
    rng, c, spec, parents, cells, extent, parent_g, T, planes, labels, tables, lengths, periodic
) -> None:
    n = parents.n_cells
    matrix = np.full(n, -1, dtype=np.int64)
    for cell in cells:
        matrix[cell] = labels.add(spec.second_phase, parent_g[cell])
    tables[f"c{c}_matrix_label"] = matrix
    if spec.pattern == "intersecting":
        fam = family_directions(spec.habit or "{111}")
        k = len(fam)
        family_label = np.full((n, k), -1, dtype=np.int64)
        for cell in cells:
            for f in range(k):
                if T is not None:  # a variant whose parent plane is the plane of the family
                    on = np.flatnonzero(np.abs(np.asarray(planes) @ fam[f]) > 1.0 - 1e-9)
                    pick = int(rng.choice(on)) if len(on) else int(rng.integers(0, len(T)))
                    g = T[pick] @ parent_g[cell]
                else:
                    g = _uniform_g(rng, 1)[0]
                family_label[cell, f] = labels.add(spec.phase, g)
        tables[f"c{c}_family"] = fam
        tables[f"c{c}_family_label"] = family_label
        tables[f"c{c}_family_phase"] = rng.random((n, k))
        tables[f"c{c}_parent_g"] = parent_g
        return
    key = f"c{c}_colony"
    pts, owner = _uniform_in_cells(rng, parents, cells, spec.colony_size, extent, lengths, periodic)
    m = len(pts)
    normal = np.empty((m, 3))
    lab = np.empty(m, dtype=np.int64)
    for i in range(m):
        gp = parent_g[owner[i]]
        if T is not None:
            k = int(rng.integers(0, len(T)))
            normal[i] = _habit_normals(spec, T, planes, gp)[k]
            lab[i] = labels.add(spec.phase, T[k] @ gp)
        else:
            normals = _habit_normals(spec, None, None, gp)
            normal[i] = normals[int(rng.integers(0, len(normals)))]
            lab[i] = labels.add(spec.phase, _uniform_g(rng, 1)[0])
    tables[key] = pts
    tables[f"{key}_parent"] = owner
    tables[f"{key}_normal"] = normal
    tables[f"{key}_spacing"] = spec.spacing.sample(rng, m) if m else np.zeros(0)
    tables[f"{key}_phase"] = rng.random(m)
    tables[f"{key}_label"] = lab


def parent_grains(
    domain: Domain, size: Distribution, rng, texture=None, packing_fraction: float = 0.35
) -> tuple[Tessellation, np.ndarray]:
    """The parent grains of a law of equivalent diameters (a Laguerre tessellation of packed
    spheres, as many cells as the domain holds grains of the mean volume; a Voronoi
    tessellation for fewer than thirty) and their crystals (matrices: uniform, or of a fibre
    ``texture``)."""
    from morphogen.models.tessellation import Laguerre, Voronoi
    from morphogen.orientations import fibre_orientations

    mean_volume = math.pi * size.moment(3) / 6.0
    n = max(1, round(domain.volume / mean_volume))
    if n < 30:  # a few grains, too large for a packing in the box: Voronoi cells
        model = Voronoi(
            n_cells=n if domain.periodic else None,
            intensity=None if domain.periodic else n / domain.volume,
        )
    else:
        model = Laguerre(
            n_cells=n if domain.periodic else None,
            intensity=None if domain.periodic else n / domain.volume,
            radius=size.scaled(0.5),
            germs="packing",
            packing_fraction=packing_fraction,
        )
    parents = model.generate(domain, rng)
    m = parents.n_cells
    euler = (
        fibre_orientations(rng, m, texture) if texture is not None else random_orientations(rng, m)
    )
    return parents, euler_to_matrix(euler)
