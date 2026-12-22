"""Superlattices of patchy tiles: square tiles that assemble by patches at their edges, after
the coarse-grained model of Lin et al. (2026) for DNA-origami tiles with sticky ends.

A tile is a rigid square of 3 x 3 beads of diameter ``σ`` (the length unit of the domain) with
patch beads at some of its twelve edge sites, three per edge (:mod:`morphogen.kernels.patchy`).
The ``design`` gives the sites that carry a patch, read clockwise around the tile (``x`` to
the right, ``y`` up) from the first site of the top edge: twelve bits, or four edge codes from
0 to 7 whose leading bit is the first site of the edge met going clockwise (the top edge read
from left to right, the right edge from top to bottom, and so on). ``"7000"`` puts three
patches on the top edge, ``"2222"`` one at the middle of each edge; the paper's file
``64610.20`` is the design ``"6461"`` at the protrusion ratio ``p = 0.20``. A patch protrudes
``p σ`` beyond its edge: its centre lies ``(1 + p) σ`` from the centre of the tile. Designs
that differ by a rotation are the same tile (:mod:`morphogen.design.patches`: 1043 designs with
at least one patch); mirror images are not.

``n`` tiles (``density`` times the area of the cross-section, by default the paper's 400 tiles
in a box of ``80 sqrt(2) σ``) start at random positions and angles in the periodic
cross-section and move by Langevin dynamics while the temperature falls along the schedule
of the paper, ``T_0`` for ``n_0`` steps, then linearly to ``T_1`` over ``n_1`` steps and to
``T_2`` over ``n_2``; patches of different tiles attract each other (truncated Lennard-Jones
of depth ``epsilon``), every other pair of beads repels. The paper's schedule is ``steps:
[1000000, 1000000, 50000000]``, some hours here; the default is 430 times shorter, so that the
tiles have bonded into clusters but not reached the order of the paper's slow cooling.

The realization is the cross-section extruded along ``axis``: the beads of the cores (phase
1) and the patches (phase 2) as discs of diameter ``σ``, a patch covered by its core where
they overlap, in the void (phase 0). Its implicit functions are exact distances to the
discs. :attr:`PatchyTileStructure.centres` and :attr:`~PatchyTileStructure.angles` keep the
final state of the tiles, whose order :mod:`morphogen.analysis` measures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen.design.patches import edge_codes, parse_design
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.kernels import patchy as K
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import pixel_centres, plane_axes
from morphogen.seeding import SeedLike, make_rng

VOID, CORE, PATCH = 0, 1, 2
#: Radius of the beads
RADIUS = 0.5 * K.SIGMA
#: The paper's schedule (steps at T_0, from T_0 to T_1, from T_1 to T_2)
PAPER_STEPS = (1_000_000, 1_000_000, 50_000_000)
#: Tiles per unit area of the paper: 400 tiles in a box of 80 sqrt(2) sigma
PAPER_DENSITY = 0.03125


def union_area(centres, radius: float) -> float:
    """The exact area of a union of discs of one ``radius``: Green's theorem on its
    boundary, the arcs of each circle that no other disc covers, ``A = 1/2 Σ ∫ (x dy - y dx)``
    over the arcs (holes included). Equal centres count once."""
    c = np.unique(np.round(np.asarray(centres, dtype=float).reshape(-1, 2), 12), axis=0)
    r = float(radius)
    two_pi = 2.0 * math.pi
    area = 0.0
    for i, (cx, cy) in enumerate(c):
        cover = []
        for j, (ox, oy) in enumerate(c):
            d = math.hypot(ox - cx, oy - cy)
            if j == i or d >= 2.0 * r:
                continue
            mid, half = math.atan2(oy - cy, ox - cx), math.acos(d / (2.0 * r))
            a, b = (mid - half) % two_pi, (mid + half) % two_pi
            cover += [(a, b)] if a <= b else [(a, two_pi), (0.0, b)]
        cover.sort()
        arcs, start = [], 0.0
        for a, b in cover:
            if a > start:
                arcs.append((start, a))
            start = max(start, b)
        if start < two_pi:
            arcs.append((start, two_pi))
        for a, b in arcs:
            area += 0.5 * (r * cx * (math.sin(b) - math.sin(a))
                           - r * cy * (math.cos(b) - math.cos(a)) + r * r * (b - a))  # fmt: skip
    return float(area)


@register_kind
class PatchyTileStructure(Microstructure):
    """Patchy tiles in the cross-section normal to ``axis``: the beads of one design
    (``offsets`` in the frame of a tile, ``is_patch``) of tiles at ``centres`` (n x 2, the
    coordinates of the plane) turned by ``angles``, periodic with the cross-section of the
    domain (the box of the dynamics)."""

    kind = "patchy_tiles"
    pointwise = True

    def __init__(self, domain, axis, design, protrusion, centres, angles, energy=0.0,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.bits = parse_design(design) if isinstance(design, str) else np.asarray(design, bool)
        self.protrusion = float(protrusion)
        self.centres = np.asarray(centres, dtype=float).reshape(-1, 2)
        self.angles = np.asarray(angles, dtype=float).reshape(-1)
        self.energy = float(energy)
        self.offsets, self.is_patch = K.tile_beads(self.bits, self.protrusion)
        self._trees: tuple | None = None

    @property
    def n_tiles(self) -> int:
        return len(self.centres)

    @property
    def design(self) -> str:
        """The edge codes of the design."""
        return edge_codes(self.bits)

    def _box(self) -> tuple[np.ndarray, np.ndarray]:
        b, c = plane_axes(self.axis)
        return self.domain.lower[[b, c]], self.domain.lengths[[b, c]]

    def beads(self) -> tuple[np.ndarray, np.ndarray]:
        """The centres of all the beads (rows, coordinates of the plane, in the box) and
        whether each is a patch (tile after tile, its core first)."""
        lower, lengths = self._box()
        c, s = np.cos(self.angles), np.sin(self.angles)
        off = self.offsets
        x = c[:, None] * off[None, :, 0] - s[:, None] * off[None, :, 1]
        y = s[:, None] * off[None, :, 0] + c[:, None] * off[None, :, 1]
        pts = (self.centres - lower)[:, None, :] + np.stack([x, y], axis=-1)
        pts = np.mod(pts.reshape(-1, 2), lengths)
        pts[pts >= lengths] = 0.0
        return pts + lower, np.tile(self.is_patch, self.n_tiles)

    def _trees_of_beads(self):
        if self._trees is None:
            lower, lengths = self._box()
            pts, patch = self.beads()
            local = np.mod(pts - lower, lengths)
            local[local >= lengths] = 0.0
            core = cKDTree(local[~patch], boxsize=lengths) if np.any(~patch) else None
            patches = cKDTree(local[patch], boxsize=lengths) if np.any(patch) else None
            self._trees = (core, patches)
        return self._trees

    def _distances(self, plane: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """The distances of points of the plane to the nearest centre of a core bead and of
        a patch bead (inf beyond ``RADIUS + reach``)."""
        lower, lengths = self._box()
        q = np.mod(np.asarray(plane, dtype=float).reshape(-1, 2) - lower, lengths)
        q[q >= lengths] = 0.0
        bound = RADIUS + reach if np.isfinite(reach) else np.inf
        out = []
        for tree in self._trees_of_beads():
            if tree is None:
                out.append(np.full(len(q), np.inf))
                continue
            d, _ = tree.query(q, k=1, distance_upper_bound=bound, workers=settings.workers())
            out.append(np.asarray(d, dtype=float))
        return out[0], out[1]

    def _phases(self, plane: np.ndarray) -> np.ndarray:
        core, patch = self._distances(plane, RADIUS)
        out = np.full(len(core), VOID, dtype=np.uint8)
        out[patch < RADIUS] = PATCH
        out[core < RADIUS] = CORE
        return out

    def _functions(self, plane: np.ndarray, reach: float) -> dict[int, np.ndarray]:
        core, patch = self._distances(plane, reach)
        with np.errstate(invalid="ignore"):
            phi_core = core - RADIUS
            phi_patch = np.maximum(patch - RADIUS, RADIUS - core)
            phi_void = RADIUS - np.minimum(core, patch)
        out = {VOID: phi_void, CORE: phi_core, PATCH: phi_patch}
        if np.isfinite(reach):
            out = {k: np.clip(v, -reach, reach) for k, v in out.items()}
        return {k: v for k, v in out.items() if k in self.implicit_phases()}

    # -- implicit functions ----------------------------------------------------------------

    def implicit_phases(self) -> list[int]:
        return [VOID, CORE, PATCH] if np.any(self.is_patch) else [VOID, CORE]

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the void (0), the cores (1) and the patches (2) at
        points: distances to the discs of the beads, ``d_c - σ/2`` for the cores, ``max(d_p -
        σ/2, σ/2 - d_c)`` for the patches (what the cores leave of them) and ``σ/2 - min(d_c,
        d_p)`` for the void, ``d_c`` and ``d_p`` the distances to the nearest centres of
        core and patch beads; within ``[-reach, reach]``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = plane_axes(self.axis)
        return self._functions(pts[:, [b, c]], float(reach))

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of the cores (phase 1) at the points."""
        return self.phase_level_sets_at(points, reach)[CORE]

    def contains(self, points) -> np.ndarray:
        """Whether points lie in a core (phase 1)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        b, c = plane_axes(self.axis)
        return self._phases(pts[:, [b, c]]) == CORE

    def _implicit(self, grid: Grid) -> dict[int, np.ndarray]:
        from morphogen.models.implicit import band_of, grid_key

        key = grid_key(grid)
        cached = getattr(self, "_fields", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        plane, shape = pixel_centres(grid, plane_axes(self.axis))
        fields = {k: v.reshape(shape).astype(np.float32)
                  for k, v in self._functions(plane, band_of(grid)).items()}  # fmt: skip
        self._fields = (key, fields)
        return fields

    def _extrude(self, plane: np.ndarray, grid: Grid) -> np.ndarray:
        out = np.broadcast_to(plane[:, :, None], (*plane.shape, grid.shape[self.axis]))
        return np.ascontiguousarray(np.moveaxis(out, 2, self.axis))

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The implicit function of a phase (see :meth:`Microstructure.phase_level_set`), the
        same along the axis."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._extrude(self._implicit(grid)[phase], grid)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The implicit function of the cores (phase 1)."""
        return self.phase_level_set(CORE, shape, voxel_size=voxel_size, grid=grid)

    def _image(self, grid: Grid) -> np.ndarray:
        plane, shape = pixel_centres(grid, plane_axes(self.axis))
        return self._extrude(self._phases(plane).reshape(shape), grid)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            return VoxelImage.from_grid(self._image(grid), grid, name="phase",
                                        metadata=self.image_metadata())  # fmt: skip
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(n * ss for n in grid.shape))
        ph = (self._image(fine) == CORE).astype(np.float32)
        nx, ny, nz = grid.shape
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    # -- description -----------------------------------------------------------------------

    def bonds(self, reach: float = 1.5) -> np.ndarray:
        """The pairs of tiles ``(i, j)``, ``i < j``, with two patches whose centres are closer
        than ``reach`` (the attraction is -0.27 epsilon at 1.5 sigma, -epsilon at its
        minimum, 1.12 sigma)."""
        if not np.any(self.is_patch):
            return np.zeros((0, 2), dtype=np.int64)
        _, patches = self._trees_of_beads()
        pairs = patches.query_pairs(float(reach), output_type="ndarray")
        owner = np.repeat(np.arange(self.n_tiles), int(np.sum(self.is_patch)))
        a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
        keep = a != b
        out = np.sort(np.column_stack([a[keep], b[keep]]), axis=1)
        return np.unique(out, axis=0) if len(out) else out.reshape(0, 2)

    def summary(self) -> dict:
        return {"n_tiles": self.n_tiles, "design": self.design,
                "energy_per_tile": self.energy / max(1, self.n_tiles)}  # fmt: skip

    def _geometry(self) -> dict:
        return {"axis": self.axis, "design": self.design, "protrusion": self.protrusion,
                "centres": self.centres.tolist(), "angles": self.angles.tolist(),
                "energy": self.energy}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, geometry["axis"], geometry["design"], geometry["protrusion"],
                   geometry["centres"], geometry["angles"], geometry.get("energy", 0.0),
                   **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class PatchyTiles(Model):
    """The self-assembly of square patchy tiles (Lin et al. 2026): tiles of 3 x 3 beads with
    patches at some of their twelve edge sites (``design``), protruding ``protrusion`` times
    the bead diameter beyond the edges, annealed by Langevin dynamics in the periodic
    cross-section normal to ``axis`` (the length unit is the bead diameter)."""

    name = "patchy_tiles"
    family = "Automata and growth"
    phases: ClassVar[dict[int, str]] = {VOID: "void", CORE: "tiles", PATCH: "patches"}
    has_level_set = False
    count_label = "tiles"

    design: str = param("2222", doc="The sites with a patch: four edge codes from 0 to 7 "
                        "(clockwise from the top edge, the leading bit the first site met "
                        "clockwise) or twelve bits", kind="str")  # fmt: skip
    protrusion: float = param(0.6, doc="The protrusion ratio p: how far the patches stand out "
                              "of the edges, over the bead diameter (0 to 1)")  # fmt: skip
    density: float = param(PAPER_DENSITY, doc="Tiles per unit area of the cross-section (the "
                           "paper's 400 tiles in a box of 80 sqrt(2))",
                           unit="1/length^2")  # fmt: skip
    n_tiles: int = param(0, doc="The number of tiles (0: the density times the area of the "
                         "cross-section)", kind="int")  # fmt: skip
    steps: tuple = param((10_000, 10_000, 100_000), doc="The steps of the schedule: at T_0, "
                         "from T_0 to T_1, from T_1 to T_2 (the paper's: 1000000, 1000000, "
                         "50000000)", kind="ints")  # fmt: skip
    temperatures: tuple = param((1.0, 0.3, 0.0), doc="The temperatures T_0, T_1, T_2 of the "
                                "schedule (k_B T over the energy of the repulsion)",
                                kind="floats")  # fmt: skip
    epsilon: float = param(1.0, doc="The depth of the attraction between two patches")
    timestep: float = param(0.01, doc="The time step (in units of sigma sqrt(m / epsilon))")
    damping: float = param(100.0, doc="The damping time of the Langevin thermostat (0: none)")
    axis: int = param(2, doc="Axis of the extrusion (the normal to the plane of the tiles)",
                      kind="int")  # fmt: skip

    def _validate(self) -> None:
        try:
            parse_design(self.design)
        except ValueError as exc:
            raise ValueError(str(exc)) from None
        if not 0.0 <= self.protrusion <= 1.0:
            raise ValueError("protrusion: from 0 to 1 (the paper's 0.1 to 1.0)")
        if not self.density > 0.0:
            raise ValueError("density: positive")
        if self.n_tiles < 0:
            raise ValueError("n_tiles: 0 (from the density) or a positive number")
        if len(self.steps) != 3 or min(self.steps) < 0:
            raise ValueError("steps: three numbers of steps, none negative")
        if len(self.temperatures) != 3 or min(self.temperatures) < 0.0:
            raise ValueError("temperatures: three temperatures, none negative")
        if self.epsilon < 0.0 or self.timestep <= 0.0 or self.damping < 0.0:
            raise ValueError("epsilon and damping: not negative; timestep: positive")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")

    @property
    def bits(self) -> np.ndarray:
        """The twelve sites, whether each has a patch (clockwise from the top edge)."""
        return parse_design(self.design)

    def tiles(self, domain: Domain) -> int:
        """The number of tiles in the cross-section of ``domain``."""
        if self.n_tiles:
            return int(self.n_tiles)
        b, c = plane_axes(self.axis)
        return max(1, round(self.density * domain.lengths[b] * domain.lengths[c]))

    def generate(self, domain: Domain, seed: SeedLike = None) -> PatchyTileStructure:
        rng, seed_info = make_rng(seed)
        b, c = plane_axes(self.axis)
        lengths = domain.lengths[[b, c]]
        offsets, is_patch = K.tile_beads(self.bits, self.protrusion)
        result = K.simulate(offsets, is_patch, self.tiles(domain), lengths, steps=self.steps,
                            temperatures=self.temperatures, epsilon=self.epsilon,
                            timestep=self.timestep, damping=self.damping,
                            seed=int(rng.integers(2**31 - 1)))  # fmt: skip
        centres = result["positions"] + domain.lower[[b, c]]
        return PatchyTileStructure(domain, self.axis, self.design, self.protrusion, centres,
                                   result["angles"], result["energy"], model=self,
                                   seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The number of tiles."""
        return float(self.tiles(domain))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The closed forms of a tile: its mass and moment of inertia (beads of unit mass),
        the area of its cores (``9 π σ²/4``: the beads touch) and of what they leave of its
        patches (exact areas of unions of discs, :func:`union_area`), and its number of
        patches; with a domain, the number of tiles and the area fractions of the phases
        when no two tiles overlap (the beads of different tiles keep 2^(1/6) sigma apart at
        zero temperature)."""
        offsets, is_patch = K.tile_beads(self.bits, self.protrusion)
        mass, inertia = K.rigid_body(offsets)
        core = float(union_area(offsets[~is_patch], RADIUS))
        patch = float(union_area(offsets, RADIUS)) - core
        out = {"mass": mass, "inertia": inertia, "core_area": core, "patch_area": patch,
               "patches": float(np.sum(is_patch))}  # fmt: skip
        if domain is not None:
            b, c = plane_axes(self.axis)
            area = float(domain.lengths[b] * domain.lengths[c])
            n = self.tiles(domain)
            out.update({"n_tiles": float(n), "volume_fraction_1": n * core / area,
                        "volume_fraction_2": n * patch / area,
                        "volume_fraction_0": 1.0 - n * (core + patch) / area})  # fmt: skip
        return out
