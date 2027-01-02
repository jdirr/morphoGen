"""Folded structures of the Miura pattern: the stacked honeycomb (Schenk & Guest 2013) and the
single folded sheet, the core of a sandwich (a foldcore).

The Miura sheet is made of equal parallelograms of sides ``a`` (``side``) and ``b``
(``crease``) and of acute angle ``φ`` (``facet_angle``), joined along straight creases. Its
state is one angle, the dihedral angle ``θ`` between two facets that share a side ``a``
(``fold_angle``: 180 degrees for the flat sheet, 0 for the sheet folded flat). In the axes
of the pattern (``x`` along the corrugation, ``y`` normal to the sheet, ``z`` across the
corrugation) the cell of the sheet is ``2 L`` by ``2 H`` and its mid-surface ``W`` high::

    cos η_z = sin²φ cos θ + cos²φ          (the angle between the creases b seen along y)
    cos η_a = 1 - 4 cos²φ / (1 + cos η_z)  (the angle between the sides a of a zigzag)
    L = a sin(η_a/2),  W = a cos(η_a/2),  H = b sin(η_z/2),  B = b cos(η_z/2)

A section at any height ``z`` is the same zigzag of walls, in the directions ``(L, ±W)``,
shifted along ``x`` by ``s(z) = B (1 - |z/H - 1|)`` (period ``2 H``): the structures are
these shifted sections, which gives every formula of this module.

* ``honeycomb``: sheets stacked along ``y``, each the mirror of the one before, joined along
  the lines where their ridges meet. A section is a grid of rhombic cells, and the cells are
  tubes that zigzag along ``z`` (Schenk & Guest 2013; Schiavone & McShane 2027).
* ``sheet``: one sheet, the core of a sandwich when its normal is that of the skins.

Both move as a mechanism with one freedom: rigid facets that turn about their creases. Its
Poisson's ratios follow from the lengths above (:attr:`MiuraFold.poisson`)::

    ν_zx = -tan²(η_z/2)      ν_zy = tan²(η_a/2) tan²(η_z/2)      ν_xy = tan²(η_a/2)

(``ν_ij = -ε_j / ε_i`` under a load along ``i``): the cells close along ``z`` and ``x``
together (auxetic) and open along ``y``. The walls are mitred at the creases and at the
joints, all ``t`` thick, so that the relative density is exact at any thickness
(docs/theory.md, §515).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.plate_lattice import _clip, _solid, slab_pieces
from morphogen.models.scale_rich_3d import _slabs, box_polyhedron
from morphogen.seeding import SeedLike, make_rng

#: The two structures of a folded pattern: sheets stacked into a honeycomb, or one sheet
FORMS = ("honeycomb", "sheet")


@dataclass(frozen=True)
class MiuraFold:
    """The geometry of a Miura sheet of mid-surfaces: the parallelogram of its facets
    (``side`` ``a``, ``crease`` ``b``, ``facet_angle`` ``φ``) at the dihedral angle
    ``fold_angle`` ``θ`` between the facets that share a side ``a`` (angles in degrees)."""

    side: float
    crease: float
    facet_angle: float
    fold_angle: float

    def __post_init__(self) -> None:
        check_positive(self.side, "side")
        check_positive(self.crease, "crease")
        if not 0.0 < self.facet_angle < 90.0:
            raise ValueError(
                "facet_angle: between 0 and 90 degrees (the acute angle of the facets)"
            )
        if not 0.0 < self.fold_angle < 180.0:
            raise ValueError("fold_angle: between 0 (folded flat) and 180 degrees (the flat sheet)")

    @cached_property
    def eta_z(self) -> float:
        """``η_z`` (radians): the angle between the two directions of the creases ``b`` in
        their projection along ``y``: twice the angle of these creases with ``x``."""
        f, t = math.radians(self.facet_angle), math.radians(self.fold_angle)
        return math.acos(math.sin(f) ** 2 * math.cos(t) + math.cos(f) ** 2)

    @cached_property
    def eta_a(self) -> float:
        """``η_a`` (radians): the angle between the two directions of the sides ``a`` of a
        zigzag, the angle of the rhombic cells of the honeycomb at their ends along ``y``."""
        f = math.radians(self.facet_angle)
        return math.acos(max(-1.0, 1.0 - 4.0 * math.cos(f) ** 2 / (1.0 + math.cos(self.eta_z))))

    @property
    def half_length(self) -> float:
        """``L = a sin(η_a / 2)``, half the period along ``x``."""
        return self.side * math.sin(0.5 * self.eta_a)

    @property
    def height(self) -> float:
        """``W = a cos(η_a / 2)``, the height of the mid-surface along ``y`` (half the
        period of the honeycomb)."""
        return self.side * math.cos(0.5 * self.eta_a)

    @property
    def half_depth(self) -> float:
        """``H = b sin(η_z / 2)``, half the period along ``z``."""
        return self.crease * math.sin(0.5 * self.eta_z)

    @property
    def shift(self) -> float:
        """``B = b cos(η_z / 2)``, the shift of the section along ``x`` over ``H``."""
        return self.crease * math.cos(0.5 * self.eta_z)

    @property
    def period(self) -> np.ndarray:
        """The rectangular cell ``(2 L, 2 W, 2 H)`` of the honeycomb."""
        return 2.0 * np.array([self.half_length, self.height, self.half_depth])

    @property
    def facet_area(self) -> float:
        """The area ``a b sin φ`` of a facet."""
        return self.side * self.crease * math.sin(math.radians(self.facet_angle))

    @property
    def slopes(self) -> np.ndarray:
        """The derivatives ``(W / L, 1, W B / (L H))`` (absolute values) of ``f(x, z) - y``,
        the height ``f`` of the sheet: normal to the facets, of length ``1 / n_y``."""
        l, w, h, b = self.half_length, self.height, self.half_depth, self.shift
        return np.array([w / l, 1.0, w * b / (l * h)])

    @property
    def rates(self) -> np.ndarray:
        """The logarithmic rates of ``(L, W, H)`` along the mechanism, for that of ``H``
        one: ``(tan²(η_z/2), -tan²(η_a/2) tan²(η_z/2), 1)``."""
        z, a = math.tan(0.5 * self.eta_z) ** 2, math.tan(0.5 * self.eta_a) ** 2
        return np.array([z, -a * z, 1.0])

    @property
    def poisson(self) -> np.ndarray:
        """The kinematic Poisson's ratios ``ν_ij = -ε_j / ε_i`` of the mechanism under a load
        along ``i`` (``nu[i, j]``; the axes of the pattern; -1 on the diagonal)."""
        from morphogen.models.auxetics import kinematic_poisson

        return kinematic_poisson(self.rates)

    def folded(self, fold_angle: float) -> MiuraFold:
        """The same facets at another ``fold_angle`` (degrees)."""
        return dataclasses.replace(self, fold_angle=float(fold_angle))

    def closed(self, strain: float) -> MiuraFold:
        """The same facets folded until the length along ``z`` is ``1 - strain`` times that of
        now (``strain`` positive in compression)."""
        s = (1.0 - float(strain)) * math.sin(0.5 * self.eta_z)
        f = math.radians(self.facet_angle)
        if not 0.0 < s < math.sin(f):
            flat = 1.0 - math.sin(f) / math.sin(0.5 * self.eta_z)
            raise ValueError(f"strain: the sheet is flat at {flat:.4g} and folded flat at 1")
        cos = (1.0 - 2.0 * s * s - math.cos(f) ** 2) / math.sin(f) ** 2
        return self.folded(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))


def _wave(u, period):
    """The triangular wave of slope ±1 of the ``period``, zero at 0: ``|u|`` about it."""
    return np.abs(u - period * np.floor(u / period + 0.5))


@register_kind
class MiuraStructure(Microstructure):
    """A Miura honeycomb or a single Miura sheet in a box: the walls (phase 1), ``thickness``
    thick about the facets of a :class:`MiuraFold` (``fold``), and the voids (phase 0).
    ``axis``: the axis of the box normal to the sheets (the ``y`` of the pattern; its ``z``
    and ``x`` are the next two in the cyclic order); ``origin``: the point of the box at the
    origin of the pattern, on a joint of the honeycomb or on the mid-plane of the sheet."""

    kind = "miura"

    def __init__(self, domain: Domain, fold: MiuraFold, thickness: float, form: str = "honeycomb",
                 axis: int = 1, origin=(0.0, 0.0, 0.0), **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.fold, self.thickness, self.form = fold, float(thickness), str(form)
        self.axis, self.origin = int(axis), np.asarray(origin, dtype=float)

    @property
    def axes(self) -> np.ndarray:
        """The axes of the box along the ``x``, ``y`` and ``z`` of the pattern."""
        return (np.array([-1, 0, 1]) + self.axis) % 3

    @property
    def half_width(self) -> float:
        """``c``: half the length of the walls along ``y``, ``t / (2 n_y)``."""
        return 0.5 * self.thickness * float(np.linalg.norm(self.fold.slopes))

    # -- the implicit function -------------------------------------------------------------

    def field(self, points) -> np.ndarray:
        """Negative in the walls, positive in the voids: the distance to the nearest facet
        plane of the layer of the point, less half the thickness (the signed distance to the
        walls away from the creases and the joints, a lower bound near them)."""
        p = (np.asarray(points, dtype=float).reshape(-1, 3) - self.origin)[:, self.axes]
        fold = self.fold
        l, w, h, b = fold.half_length, fold.height, fold.half_depth, fold.shift
        x = p[:, 0] - b * (1.0 - _wave(p[:, 2] - h, 2.0 * h) / h)
        if self.form == "sheet":
            f = w * (_wave(x, 2.0 * l) / l - 0.5)
            off = np.abs(p[:, 1] - f)
        else:  # the two families of walls, y = ± (W / L) x + 2 j W
            up = _wave(p[:, 1] - w / l * x, 2.0 * w)
            off = np.minimum(up, _wave(p[:, 1] + w / l * x, 2.0 * w))
        return (off - self.half_width) / float(np.linalg.norm(fold.slopes))

    def contains(self, points) -> np.ndarray:
        return self.field(points) < 0.0

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """:meth:`field` at the points (it is not clipped: ``reach`` does not change it)."""
        return self.field(points)

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        meta = self.image_metadata()
        if ss == 1:
            data = _slabs(grid, 1, lambda p: (self.field(p) < 0).astype(np.uint8), np.uint8)
            return VoxelImage.from_grid(data, grid, name="phase", metadata=meta)
        data = _slabs(grid, ss, lambda p: self.field(p) < 0, np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=meta)

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """:meth:`field` at the centres of the voxels."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = _slabs(grid, 1, lambda p: self.field(p).astype(np.float32), np.float32)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    # -- the exact pieces ------------------------------------------------------------------

    def convex_pieces(self) -> tuple[list[tuple], np.ndarray, np.ndarray]:
        """Convex pieces that partition the box: the voids (phase 0, cell 0) and the panels
        of the walls (phase 1; cells 1 and 2, the two families of facets of the honeycomb,
        1 for the sheet), cut at the layers of the pattern, for the exact meshes of
        :func:`morphogen.mesh.exact.polyhedral_mesh`."""
        fold, c = self.fold, self.half_width
        l, w, h = fold.half_length, fold.height, fold.half_depth
        ax, ay, az = self.axes
        lower, upper = self.domain.lower, self.domain.upper
        edge = 1e-9 * h
        first = math.floor((lower[az] - self.origin[az]) / h + 1e-9)
        last = math.ceil((upper[az] - self.origin[az]) / h - 1e-9)
        pieces, phase, cell = [], [], []
        for k in range(first, last):  # the layers between two creases
            lo, hi = lower.copy(), upper.copy()
            lo[az] = max(lo[az], self.origin[az] + k * h)
            hi[az] = min(hi[az], self.origin[az] + (k + 1) * h)
            if hi[az] - lo[az] <= edge:
                continue
            slope = fold.shift / h * (1.0 if k % 2 == 0 else -1.0)
            at = (
                self.origin[ax]
                + (0.0 if k % 2 == 0 else fold.shift)
                - slope * (self.origin[az] + k * h)
            )  # the section of this layer is shifted by x = at + slope z
            across = np.zeros(3)
            across[ax], across[az] = 1.0, -slope
            if self.form == "honeycomb":
                normals, offsets = [], []
                for sign in (-1.0, 1.0):  # y ± (W / L)(x - at - slope z) = origin + 2 j W
                    n = sign * w / l * across
                    n[ay] = 1.0
                    normals.append(n / np.linalg.norm(n))
                    offsets.append((self.origin[ay] + sign * w / l * at) / np.linalg.norm(n))
                size = float(np.linalg.norm(fold.slopes))
                out = slab_pieces(normals, offsets, [2.0 * w / size] * 2,
                                  [0.5 * self.thickness] * 2, np.zeros((2, 3)), lo, hi)  # fmt: skip
                pieces += out[0]
                phase += out[1].tolist()
                cell += out[2].tolist()
                continue
            self._sheet_layer(lo, hi, across, at, c, pieces, phase, cell)
        return pieces, np.asarray(phase, dtype=np.int64), np.asarray(cell, dtype=np.int64)

    def _sheet_layer(self, lo, hi, across, at, c, pieces, phase, cell) -> None:
        """The pieces of a layer ``[lo, hi]`` of the single sheet, strip of half a zigzag by
        strip: the wall between the voids on its two sides."""
        fold = self.fold
        l, w = fold.half_length, fold.height
        ay = self.axes[1]
        scale = float(np.max(hi - lo))
        tol, tiny = 1e-12 * scale, 1e-14 * scale**3
        box = box_polyhedron(lo, hi)
        unit = across / np.linalg.norm(across)
        u = (box[0] @ across - at) / l
        for j in range(math.floor(u.min()) - 1, math.ceil(u.max()) + 1):
            strip = _clip(box, unit, (at + (j + 1) * l) / np.linalg.norm(across), -2, tol)
            strip = _clip(strip, -unit, -(at + j * l) / np.linalg.norm(across), -2, tol)
            if not _solid(strip, tiny):
                continue
            # the height of the facet: y = mid + up (W / L)(x - at - slope z - j L)
            up = 1.0 if j % 2 == 0 else -1.0
            n = -up * w / l * across
            n[ay] = 1.0
            size = float(np.linalg.norm(n))
            level = self.origin[ay] - 0.5 * up * w - up * w / l * (at + j * l)
            for sign, kind in ((1.0, 0), (-1.0, 0), (0.0, 1)):
                if sign:  # the void beyond a face of the wall
                    part = _clip(strip, -sign * n / size, (-sign * level - c) / size, 0, tol)
                else:
                    part = _clip(strip, n / size, (level + c) / size, 0, tol)
                    part = _clip(part, -n / size, (c - level) / size, 0, tol)
                if _solid(part, tiny):
                    pieces.append(part)
                    phase.append(kind)
                    cell.append(kind)

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        """The form, the cells of the box and the half-periods of the pattern."""
        period = self.fold.period
        cells = self.domain.lengths[self.axes] / period
        out = {"form": self.form, "thickness": self.thickness}
        out["cells"] = "x".join(
            f"{v:g}" for k, v in enumerate(cells) if self.form == "honeycomb" or k != 1
        )
        out.update(L=self.fold.half_length, W=self.fold.height, H=self.fold.half_depth)
        return out

    def _geometry(self) -> dict:
        return {
            "fold": dataclasses.asdict(self.fold),
            "thickness": self.thickness,
            "form": self.form,
            "axis": self.axis,
            "origin": self.origin.tolist(),
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        return cls(domain, MiuraFold(**geometry["fold"]), geometry["thickness"], geometry["form"],
                   geometry["axis"], geometry["origin"], **kwargs)  # fmt: skip


@register
@dataclass(frozen=True)
class MiuraOrigami(Model):
    """Folded structures of the Miura pattern, with exact density and kinematics: the
    honeycomb of stacked sheets and the single sheet, the folded core of a sandwich.

    The facets are parallelograms of sides ``side`` (``a``) and ``crease`` (``b``) and of
    acute angle ``facet_angle`` (``φ``); ``fold_angle`` (``θ``) is the dihedral angle between
    two facets that share a side ``a`` (180 degrees: flat). ``form``:

    * ``honeycomb``: sheets stacked and joined along their ridges (Schenk & Guest 2013), a
      grid of rhombic tubes that zigzag: it shortens along two axes together (auxetic) and
      widens along the third;
    * ``sheet``: one sheet at the middle of the domain, ``W`` high (plus its walls): the core
      of a sandwich whose skins are normal to ``axis``.

    Give the ``thickness`` of the walls, or the target ``volume_fraction`` (exact: that of a
    cell of the honeycomb, or that of the sheet over its own height). ``axis`` is the axis
    normal to the sheets; the two other axes of the pattern follow it in the cyclic order:
    its ``z`` (the axis of the tubes, along which the paper of Schiavone & McShane crushes
    them), then its ``x`` (the corrugation). :meth:`cell_domain` gives the domains of whole
    cells. The theory gives the cell, the exact relative density and specific surface and the
    kinematic Poisson's ratios of the folding mechanism (docs/theory.md, §515);
    :func:`morphogen.mesh.folded.folded_mesh` the meshes that follow the walls.
    """

    name = "miura_origami"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "walls"}
    count_label = "unit cells"

    form: str = param(
        "honeycomb",
        doc="honeycomb (stacked sheets, rhombic tubes that zigzag) or sheet (one folded sheet: "
        "the core of a sandwich)",
        kind="str",
    )
    side: float = param(1.25, doc="Side a of the facets, along the zigzags", unit="length")
    crease: float = param(1.0, doc="Side b of the facets, between the zigzags", unit="length")
    facet_angle: float = param(49.1, doc="Acute angle φ of the facets (0 to 90)", unit="degrees")
    fold_angle: float = param(
        60.0,
        doc="Dihedral angle θ between the facets that share a side a (180: flat; 0: folded flat)",
        unit="degrees",
    )
    thickness: float | None = param(None, doc="Thickness of the walls", unit="length")
    volume_fraction: float | None = param(
        None, doc="Target relative density (exact: the thickness is solved)", kind="fraction"
    )
    axis: int = param(
        1,
        doc="Axis normal to the sheets (0, 1 or 2); the axis of the tubes is the next one, the "
        "corrugation the last",
        kind="int",
    )

    def _validate(self) -> None:
        if self.form not in FORMS:
            raise ValueError(f"form: one of {list(FORMS)}, got {self.form!r}")
        fold = self.fold  # the facets and their angles
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if (self.thickness is None) == (self.volume_fraction is None):
            raise ValueError("give exactly one of 'thickness' and 'volume_fraction'")
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
            return
        check_positive(self.thickness, "thickness")
        if self.form == "honeycomb" and self.wall_share >= 1.0:
            full = fold.height / float(np.linalg.norm(fold.slopes))
            raise ValueError(f"thickness: the walls fill the cells (less than {2 * full:.4g})")

    # -- geometry --------------------------------------------------------------------------

    @property
    def fold(self) -> MiuraFold:
        """The geometry of the folded mid-surfaces (:class:`MiuraFold`)."""
        return MiuraFold(self.side, self.crease, self.facet_angle, self.fold_angle)

    @property
    def wall_thickness(self) -> float:
        """The thickness of the walls, solved from the volume fraction if needed."""
        if self.thickness is not None:
            return float(self.thickness)
        fold = self.fold
        size = float(np.linalg.norm(fold.slopes))  # a wall is t size long along y
        f = float(self.volume_fraction)
        if self.form == "honeycomb":  # f = 1 - (1 - t size / 2 W)^2
            return 2.0 * fold.height * (1.0 - math.sqrt(1.0 - f)) / size
        return f * fold.height / ((1.0 - f) * size)  # f = t size / (W + t size)

    @property
    def wall_share(self) -> float:
        """The length of a wall along ``y`` over the period ``2 W`` of a family of walls: the
        share ``ω = t / (2 W n_y)`` of a side of the rhombic cells that a wall covers."""
        fold = self.fold
        return self.wall_thickness * float(np.linalg.norm(fold.slopes)) / (2.0 * fold.height)

    @property
    def core_height(self) -> float:
        """The height of the single sheet along its normal, its walls included."""
        fold = self.fold
        return fold.height + self.wall_thickness * float(np.linalg.norm(fold.slopes))

    @property
    def period(self) -> np.ndarray:
        """The lengths of the cell along the axes of the domain (for the single sheet, its
        height along ``axis``)."""
        cell = self.fold.period
        if self.form == "sheet":
            cell[1] = self.core_height
        out = np.empty(3)
        out[(np.array([-1, 0, 1]) + self.axis) % 3] = cell
        return out

    def cell_domain(self, cells=1, *, periodic: bool | None = None,
                    origin=(0.0, 0.0, 0.0)) -> Domain:  # fmt: skip
        """A domain of whole cells (``cells``: one number, or one per axis of the domain);
        for the single sheet, as high as it along ``axis`` and not periodic (a core between
        its skins) unless asked."""
        n = np.broadcast_to(np.asarray(cells, dtype=int), (3,)).copy()
        if self.form == "sheet":
            n[self.axis] = 1
        if periodic is None:
            periodic = self.form == "honeycomb"
        return Domain(tuple(n * self.period), origin=origin, periodic=periodic)

    def generate(self, domain: Domain, seed: SeedLike = None) -> MiuraStructure:
        _, seed_info = make_rng(seed)
        self._check_domain(domain)
        sheet = self.form == "sheet"
        if sheet and domain.lengths[self.axis] < self.core_height * (1.0 - 1e-9):
            raise ValueError(
                f"miura_origami: the sheet is {self.core_height:.6g} high along the axis "
                f"{self.axis}, the domain {domain.lengths[self.axis]:.6g}"
            )
        if domain.periodic:
            ratio = domain.lengths / self.period
            if sheet:
                ratio[self.axis] = 1.0
            if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)):
                raise ValueError(
                    "miura_origami: a periodic domain must contain a whole number of cells "
                    f"(domain {domain.size}, cell {tuple(float(v) for v in self.period)}: "
                    "see cell_domain)"
                )
        origin = domain.lower.copy()
        if sheet:
            origin[self.axis] = domain.center[self.axis]
        return MiuraStructure(domain, self.fold, self.wall_thickness, self.form, self.axis, origin,
                              model=self, seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        """The number of cells in the domain."""
        cells = domain.lengths / self.period
        if self.form == "sheet":
            cells[self.axis] = 1.0
        return float(np.prod(cells))

    def _named(self, prefix: str, table: np.ndarray) -> dict[str, float]:
        """The off-diagonal terms of a table of the axes of the pattern, named by the axes
        of the domain (1, 2, 3)."""
        axes = (np.array([-1, 0, 1]) + self.axis) % 3
        out = {}
        for i in range(3):
            for j in range(3):
                p, q = int(np.flatnonzero(axes == i)[0]), int(np.flatnonzero(axes == j)[0])
                if i != j:
                    out[f"{prefix}{i + 1}{j + 1}_kinematic"] = float(table[p, q])
        return out

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The cell, the thickness of the walls, the relative density (exact, and to first
        order: the facets times their thickness) and the specific surface (the faces of the
        walls) of a cell — for the single sheet over its own height, or over that of the
        domain —, and the kinematic Poisson's ratios of the folding (``nu31_kinematic``: the
        contraction along 1 under a load along 3, in the axes of the domain)."""
        fold, t, w = self.fold, self.wall_thickness, self.wall_share
        l, h = fold.half_length, fold.half_depth
        out = {f"period_{k + 1}": float(p) for k, p in enumerate(self.period)}
        out["wall_thickness"] = t
        if self.form == "honeycomb":
            volume = 8.0 * l * fold.height * h
            out["volume_fraction"] = 1.0 - (1.0 - w) ** 2
            out["volume_fraction_first_order"] = 8.0 * fold.facet_area * t / volume
            out["specific_surface"] = 16.0 * fold.facet_area * (1.0 - w) / volume
        else:
            height = self.core_height if domain is None else float(domain.lengths[self.axis])
            out["core_height"] = self.core_height
            out["volume_fraction"] = t * float(np.linalg.norm(fold.slopes)) / height
            out["volume_fraction_first_order"] = fold.facet_area * t / (l * h * fold.height)
            out["specific_surface"] = 2.0 * fold.facet_area / (l * h * height)
        out.update(self._named("nu", fold.poisson))
        return out
