"""Multi-material sandwiches: plates, ceramic tiles, architected cores and fibrous media
stacked along an axis (armour against impacts and projectiles).

Armour stacks layers that each do a share of the work (Crouch 2017): a hard strike face of
ceramic tiles that blunts and erodes the projectile, a backing that catches what passes and
takes its energy (plates of metal, laminates of fabrics), fibrous layers that stop it by
the tension of their fibres (woven fabrics, nonwoven felts), cores that crush (honeycombs,
lattices, foams) and spread the load in space and time, and the adhesives and liners
between them. The model stacks such layers along ``axis``, from the lower face of the box
raised by ``offset``, each a slab of its ``thickness`` (a mapping per layer, ``layers``):

* a **plate** (the default): the slab all of the phase of the layer (a metal, a ceramic,
  an adhesive, a liner);
* **tiles** (``tiles``: ``square`` or ``hexagonal``): a mosaic of tiles of the phase of the
  layer, their centres ``tile_size`` apart (the side of the squares, the width across flats
  of the hexagons, joints included), separated by joints ``joint`` wide of the phase
  ``matrix`` (an adhesive, or a void), the tiling shifted in the plane by ``offset`` (two
  lengths). The tiles fill the share ``((s - g) / s)^2`` of the plane for both tilings
  (:func:`tile_fraction`). A periodic box holds whole tiles: along the first axis of the
  plane a whole number of tile sizes, along the second a whole number of them (squares)
  or of ``sqrt(3)`` tile sizes (hexagons: two rows);
* a **model** (``model``: a mapping with its ``type``): any model of morphoGen realized in
  the box of the layer (the plane of the box, ``box`` thick along the axis and centred on
  the layer; its thickness by default), its solid phases given the phase of the layer and
  its phase 0 the phase ``matrix``, or a phase of the sandwich per phase of the model
  (``phases``: a mapping): honeycombs, strut and plate lattices, TPMS, foams (a periodic
  box: whole cells along the thickness too);
* a **fabric** (``fabric``): a model of fibres with the defaults of a fibrous medium, the
  other keys of the layer passed to that model (their ``radius`` and ``volume_fraction``
  for felts and mats, the sizes of the yarns for weaves):

  ``felt``
      a nonwoven felt: curved fibres (``curved_fibers``) whose first directions lie in
      the Gaussian girdle about the axis (σ = 0.25 rad: mostly in the plane of the felt,
      some across it), of persistence twice their length, a third of the smallest edge of
      the plane by default;
  ``mat``
      a chopped strand mat: straight strands without overlap in the plane
      (``hardcore_fibers``), a third of the smallest edge of the plane long by default;
  ``woven``
      plies of a 2D weave (``woven_textile``, plain by default);
  ``woven_3d``
      a 3D weave (``woven_textile``, orthogonal by default).

  Felts and mats are realized in a box as tall as the smallest edge of the plane (in a
  periodic box, their fibres must be shorter than half of every edge) and cut to the
  layer; a weave fills a box of the thickness of the layer, at least that of its plies.

The phase of each layer is its rank from 1 (``phase`` chooses another one: layers of one
material may share it), ``matrix`` is 0 (void) by default, and the box beyond the stack is
``outside`` (0). The realizations are evaluated point by point (the models of the layers
by their point queries). The theory gives the thickness of the stack and the share of each
phase in it where it is known (plates, tiles, and the models whose theory gives their
volume fraction); :mod:`morphogen.dynamics.armour` gives the areal density of a
realization and the closed forms of impacts on its layers.

**Implicit functions.** The axis is cut into intervals, the layers and the box beyond the
stack (over one period of a periodic box, the layers cut to it). With ``phi_k^j`` the
function of the phase ``k`` in the interval ``j`` — -inf in a plate of the phase or in the
box beyond the stack of the phase ``outside``, the signed distance to the nearest tile
(a square; a hexagon: the point folded by its symmetries onto the sector of one side, then
its distance to that side) and its opposite in the joints, the least of the functions of
the phases of a model that take the phase, +inf where the interval has not the phase —,
``s_j`` the signed distance to the interval and ``d_j`` the distance to its lower face::

    phi_k = min( min_j max(phi_k^j, s_j), min_j max(phi_k^(j-1), phi_k^j, d_j - w_j) )

as the bands of a graded structure (:mod:`morphogen.models.graded`): the second terms glue
two intervals along their face where both have the phase (``w_j``: half the thinner, or
less than the reach), the last to the first across the faces of a periodic box, so that a
phase that continues across a face has no interface there (the struts of a core on its
skin, the joints of tiles on their adhesive). Its sign is that of the phases at any point;
the exact meshes (:mod:`morphogen.mesh.exact`) follow its zeros. A layer whose model has
the functions of its phases on grids only leaves the sandwich without point-wise functions;
on grids, that layer keeps the sign of its phases (``±`` the band of the grid).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import (
    Microstructure,
    Model,
    get_model,
    model_from_config,
    param,
    register,
    register_kind,
)
from morphogen.models.implicit import (
    band_of,
    functions_at,
    phases_of,
    point_functions,
    sampled_spacing,
)
from morphogen.seeding import SeedLike, make_rng, seed_from_description

#: The tilings of the tiles of a layer
TILINGS = ("square", "hexagonal")
#: The fibrous media of the layers, by the model that realizes them
FABRICS = {"felt": "curved_fibers", "mat": "hardcore_fibers", "woven": "woven_textile",
           "woven_3d": "woven_textile"}  # fmt: skip
#: The kinds of layers
KINDS = ("plate", "tiles", "model", *FABRICS)
#: The keys of a layer (the other keys of a fabric go to its model)
KEYS = ("thickness", "name", "phase", "matrix", "tiles", "tile_size", "joint", "offset",
        "model", "fabric", "phases", "box")  # fmt: skip
#: The share of the smallest edge of the plane that the fibres of a felt or a mat span
FIBRE_LENGTH = 1.0 / 3.0
#: The edge of a plane larger than any fibre, where the parameters of a fabric are checked
_ANY_PLANE = 1e12
#: The girdle of the first directions of the fibres of a felt (radians about the axis)
FELT_GIRDLE = 0.25
#: Points evaluated at once
_CHUNK = 1 << 20
_SQRT3 = math.sqrt(3.0)


def tile_fraction(tile_size: float, joint: float) -> float:
    """The share of the plane in the tiles of a square or hexagonal tiling of tiles whose
    centres lie ``tile_size`` apart, separated by joints ``joint`` wide: ``((s - g) /
    s)^2``, the tile and its cell being similar polygons of sizes ``s - g`` and ``s``."""
    s, g = float(tile_size), float(joint)
    if not s > 0.0 or not 0.0 <= g < s:
        raise ValueError("tile_fraction: a tile size > 0 and a joint in [0, tile size)")
    return ((s - g) / s) ** 2


def _number(value, where: str, *, positive: bool = True) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{where}: a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: a number, got {value!r}") from None
    if not math.isfinite(out) or (positive and not out > 0.0) or out < 0.0:
        raise ValueError(f"{where}: a {'positive' if positive else 'non-negative'} number, "
                         f"got {value!r}")  # fmt: skip
    return out


def _finite(value, where: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{where}: a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: a number, got {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(f"{where}: a finite number, got {value!r}")
    return out


def _phase(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, str)):
        raise ValueError(f"{where}: a phase from 0 to 255, got {value!r}")
    try:
        out = int(value)
    except ValueError:
        raise ValueError(f"{where}: a phase from 0 to 255, got {value!r}") from None
    if not 0 <= out <= 255:
        raise ValueError(f"{where}: a phase from 0 to 255, got {value!r}")
    return out


def _spec(i: int, layer) -> dict:
    """The description of the layer ``i`` of a sandwich, checked: its kind, thickness,
    phases and the keys of its kind (the other keys of a fabric in ``extra``)."""
    where = f"layers[{i}]"
    if not isinstance(layer, dict):
        raise ValueError(f"{where}: a mapping (its thickness, and tiles, a model or a fabric)")
    given = [k for k in ("tiles", "model", "fabric") if layer.get(k) is not None]
    if len(given) > 1:
        raise ValueError(f"{where}: one of tiles, model and fabric, got {given}")
    kind = "plate" if not given else given[0]
    if kind == "fabric":
        kind = str(layer["fabric"])
        if kind not in FABRICS:
            raise ValueError(f"{where}.fabric: one of {', '.join(FABRICS)}, got {kind!r}")
    extra = {k: v for k, v in layer.items() if k not in KEYS}
    if extra and kind not in FABRICS:
        raise ValueError(f"{where}: unknown keys {sorted(extra)}; a layer takes "
                         f"{', '.join(KEYS)}")  # fmt: skip
    if extra:
        names = [f.name for f in dataclasses.fields(get_model(FABRICS[kind]))]
        unknown = sorted(set(extra) - set(names))
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}; a layer of {kind} takes "
                             f"{', '.join((*KEYS, *names))}")  # fmt: skip
    if "thickness" not in layer:
        raise ValueError(f"{where}: its thickness")
    out = {"kind": kind, "thickness": _number(layer["thickness"], f"{where}.thickness"),
           "name": str(layer.get("name") or kind),
           "phase": None if layer.get("phase") is None else _phase(layer["phase"],
                                                                   f"{where}.phase"),
           "matrix": _phase(layer.get("matrix", 0), f"{where}.matrix"), "extra": extra}  # fmt: skip
    tile_keys = [k for k in ("tile_size", "joint", "offset") if layer.get(k) is not None]
    if kind != "tiles" and tile_keys:
        raise ValueError(f"{where}: {', '.join(tile_keys)} only for tiles")
    if kind == "tiles":
        tiling = str(layer["tiles"])
        if tiling not in TILINGS:
            raise ValueError(f"{where}.tiles: one of {', '.join(TILINGS)}, got {tiling!r}")
        if layer.get("tile_size") is None:
            raise ValueError(f"{where}: the tile_size of its tiles")
        size = _number(layer["tile_size"], f"{where}.tile_size")
        joint = _number(layer.get("joint", 0.0), f"{where}.joint", positive=False)
        if not joint < size:
            raise ValueError(f"{where}: joints narrower than the tile size")
        offset = layer.get("offset", (0.0, 0.0))
        if np.ndim(offset) != 1 or len(offset) != 2:
            raise ValueError(f"{where}.offset: two lengths in the plane, got {offset!r}")
        out.update(tiling=tiling, tile_size=size, joint=joint,
                   offset=tuple(_finite(v, f"{where}.offset") for v in offset))  # fmt: skip
    if kind in ("plate", "tiles"):
        for key in ("phases", "box"):
            if layer.get(key) is not None:
                raise ValueError(f"{where}: {key} only for a model or a fabric")
        return out
    if kind == "model":
        model = layer["model"]
        if not isinstance(model, (dict, Model)):
            raise ValueError(f"{where}.model: a model (a mapping with its 'type')")
        out["model"] = model
        if not layer.get("name"):  # named after its model
            out["name"] = str(model.get("type") or kind) if isinstance(model, dict) else model.name
    phases = layer.get("phases")
    if phases is not None:
        if not isinstance(phases, dict):
            raise ValueError(f"{where}.phases: a mapping of the phases of its model to "
                             "those of the sandwich")  # fmt: skip
        phases = {str(_phase(k, f"{where}.phases")): _phase(v, f"{where}.phases")
                  for k, v in phases.items()}  # fmt: skip
    out["phases"] = phases
    box = layer.get("box")
    out["box"] = None if box is None else _number(box, f"{where}.box")
    if out["box"] is not None and out["box"] < out["thickness"]:
        raise ValueError(f"{where}.box: at least the thickness of the layer")
    return out


def _solid_fraction(model: Model, domain: Domain | None) -> float | None:
    """The expected share of the box of a layer in the solid phases of its model: the
    volume fraction of a model of two phases, the yarns of a weave; None when unknown."""
    from morphogen.models.graded import _expected_volume_fraction

    if set(model.active_phases()) == {0, 1}:
        return _expected_volume_fraction(model, domain)
    if model.name == "woven_textile":  # the warp, weft and binders are solid
        try:
            value = model.theory(domain).get("yarn_fraction")
        except (ValueError, NotImplementedError):
            return None
        return None if value is None else float(value)
    return None


def _axis_vector(axis: int) -> list[float]:
    v = [0.0, 0.0, 0.0]
    v[axis] = 1.0
    return v


def _plane_edge(domain: Domain, axis: int) -> float:
    return float(min(domain.lengths[a] for a in range(3) if a != axis))


def fabric_config(fabric: str, axis: int, edge: float, **parameters) -> dict:
    """The configuration of the model of a fibrous medium (:data:`FABRICS`) stacked along
    ``axis`` in a box whose plane has ``edge`` as its smallest edge: its defaults (see the
    module) updated by ``parameters``."""
    if fabric not in FABRICS:
        raise ValueError(f"fabric: one of {', '.join(FABRICS)}, got {fabric!r}")
    cfg: dict = {"type": FABRICS[fabric]}
    if fabric == "felt":
        length = float(parameters.get("length", FIBRE_LENGTH * edge))
        cfg.update(shape="worm_like", length=length, persistence=2.0 * length, segments=12,
                   orientation={"type": "girdle", "sigma": FELT_GIRDLE,
                                "axis": _axis_vector(axis)})  # fmt: skip
    elif fabric == "mat":
        cfg.update(length=FIBRE_LENGTH * edge,
                   orientation={"type": "planar", "normal": _axis_vector(axis)})  # fmt: skip
    else:
        cfg.update(weave="plain" if fabric == "woven" else "orthogonal", axis=axis)
    cfg.update(parameters)
    return cfg


def _fabric_model(i: int, spec: dict, axis: int, edge: float) -> Model:
    """The model of the layer ``i``, a fabric (see :func:`fabric_config`)."""
    try:
        return model_from_config(fabric_config(spec["kind"], axis, edge, **spec["extra"]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"layers[{i}] ({spec['kind']}): {exc}") from None


def _slab(domain: Domain, axis: int, lower: float, upper: float, box: float) -> Domain:
    """The box of a layer: the plane of the box, ``box`` thick along the axis, centred on
    the layer."""
    size, origin = list(domain.size), list(domain.origin)
    size[axis] = box
    origin[axis] = 0.5 * (lower + upper) - 0.5 * box
    return Domain(size=tuple(size), origin=tuple(origin), periodic=domain.periodic,
                  unit=domain.unit)  # fmt: skip


def _check_whole_tiles(domain: Domain, axis: int, spec: dict, i: int) -> None:
    if not domain.periodic:
        return
    b, c = (a for a in range(3) if a != axis)
    s = spec["tile_size"]
    periods = (s, s) if spec["tiling"] == "square" else (s, _SQRT3 * s)
    for a, p in zip((b, c), periods, strict=True):
        n = float(domain.lengths[a]) / p
        if round(n) < 1 or abs(n - round(n)) > 1e-6 * max(1.0, n):
            raise ValueError(
                f"layers[{i}]: a periodic box holds whole tiles: its edge {domain.lengths[a]:g} "
                f"along the axis {a} is not a whole number of {p:g} (the period of "
                f"{spec['tiling']} tiles {s:g} apart)"
            )


@register_kind
class SandwichStructure(Microstructure):
    """A realization of a sandwich: its layers along ``axis`` (mappings: their kind, lower
    and upper faces, phases and tiles) and the realizations of the models of its layers,
    by their index."""

    kind = "sandwich"
    pointwise = True  # its layers by their point queries

    def __init__(self, domain: Domain, axis: int, layers, parts=None, outside: int = 0,
                 **kwargs) -> None:  # fmt: skip
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.layers = [dict(layer) for layer in layers]
        self.parts = {int(k): v for k, v in (parts or {}).items()}
        self.outside = int(outside)
        self._lower = np.array([float(layer["lower"]) for layer in self.layers])
        self._upper = np.array([float(layer["upper"]) for layer in self.layers])
        self._slots = self._axis_slots()
        self._pointwise: dict[int, bool] | None = None
        self._phases: list[int] | None = None

    @property
    def plane_axes(self) -> tuple[int, int]:
        b, c = (a for a in range(3) if a != self.axis)
        return b, c

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def thickness(self) -> float:
        """The thickness of the stack."""
        return float(self._upper[-1] - self._lower[0]) if self.layers else 0.0

    def layer_bounds(self) -> list[tuple[float, float]]:
        """The lower and upper faces of the layers along the axis."""
        return [(float(a), float(b)) for a, b in zip(self._lower, self._upper, strict=True)]

    def layer_at(self, points) -> np.ndarray:
        """The index of the layer of each point (-1: outside the stack)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self._layer_at(self._along(pts[:, self.axis]))

    def _along(self, z: np.ndarray) -> np.ndarray:
        if self.domain.periodic:
            lo, length = float(self.domain.lower[self.axis]), float(self.domain.lengths[self.axis])
            z = lo + np.mod(z - lo, length)
        return z

    def _layer_at(self, z: np.ndarray) -> np.ndarray:
        if not self.layers:
            return np.full(z.shape, -1, dtype=np.int64)
        k = np.searchsorted(self._lower, z, side="right") - 1
        inside = (k >= 0) & (z < self._upper[np.clip(k, 0, None)])
        return np.where(inside, k, -1)

    # -- the layers at points -------------------------------------------------------------

    def _tile_offsets(self, layer: dict, u: np.ndarray, v: np.ndarray):
        """The offsets of points of the plane (its two coordinates) from the centre of the
        nearest tile of a layer, and their distances to that centre across flats (the
        largest of their projections on the normals of the sides)."""
        b, c = self.plane_axes
        s = float(layer["tile_size"])
        x = u - float(self.domain.lower[b]) - float(layer["offset"][0])
        y = v - float(self.domain.lower[c]) - float(layer["offset"][1])
        if layer["tiling"] == "square":  # cells [0, s)^2, tiles at their centres
            rx = np.mod(x, s) - 0.5 * s
            ry = np.mod(y, s) - 0.5 * s
            return rx, ry, np.maximum(np.abs(rx), np.abs(ry))
        # hexagons: the Voronoi cells of a triangular lattice of spacing s, the nearest
        # centre among those of its two rectangular sub-lattices (s by s sqrt 3)
        h = _SQRT3 * s
        best = None
        for ox, oy in ((0.5 * s, 0.25 * h), (0.0, 0.75 * h)):
            rx = x - ox - s * np.round((x - ox) / s)
            ry = y - oy - h * np.round((y - oy) / h)
            d2 = rx * rx + ry * ry
            if best is None:
                best, bx, by = d2, rx, ry
            else:
                closer = d2 < best
                best = np.where(closer, d2, best)
                bx, by = np.where(closer, rx, bx), np.where(closer, ry, by)
        across = np.maximum.reduce([np.abs(bx), np.abs(0.5 * bx + 0.5 * _SQRT3 * by),
                                    np.abs(-0.5 * bx + 0.5 * _SQRT3 * by)])  # fmt: skip
        return bx, by, across

    def _tiles(self, layer: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Whether points of the plane (its two coordinates) lie in a tile of a layer."""
        s, g = float(layer["tile_size"]), float(layer["joint"])
        return self._tile_offsets(layer, u, v)[2] <= 0.5 * (s - g)

    def _tile_distance(self, layer: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """The signed distance of points of the plane to the tiles of a layer (negative in
        them; its sign that of :meth:`_tiles`): to the square of the nearest tile, or to its
        hexagon (its flats across the first axis of the plane: the point folded by the
        symmetries of the hexagon onto the sector of one side, then its distance to that
        side), the nearest tile of the point by the symmetries of the tiling."""
        s, g = float(layer["tile_size"]), float(layer["joint"])
        half = 0.5 * (s - g)
        rx, ry, across = self._tile_offsets(layer, u, v)
        if layer["tiling"] == "square":
            qx, qy = np.abs(rx) - half, np.abs(ry) - half
            d = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
            d = d + np.minimum(np.maximum(qx, qy), 0.0)
        else:  # folded onto the sector of one side, then the distance to that side
            px, py = np.abs(ry), np.abs(rx)
            fold = np.minimum(0.5 * py - 0.5 * _SQRT3 * px, 0.0)
            px, py = px + _SQRT3 * fold, py - fold
            px = px - np.clip(px, -half / _SQRT3, half / _SQRT3)
            d = np.hypot(px, py - half)
        d = np.abs(d)
        return np.where(across <= half, -d, d)

    def _table(self, i: int) -> np.ndarray:
        """The phase of the sandwich of each phase of the model of the layer ``i``."""
        layer = self.layers[i]
        table = np.full(256, int(layer["phase"]), dtype=np.uint8)
        table[0] = int(layer["matrix"])
        for k, v in (layer.get("phases") or {}).items():
            table[int(k)] = int(v)
        return table

    def _model_phases(self, i: int, points: np.ndarray, spacing=None) -> np.ndarray:
        part = self.parts[i]
        if self.domain.periodic:  # the plane wrapped into the box of the layer
            points = part.domain.wrap(points)
        return self._table(i)[phases_of(part, points, spacing)]

    def phases_at(self, points, spacing=None) -> np.ndarray:
        """The phase at points of space (``spacing``: that of the image of a layer whose model
        has no point queries)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        k = self._layer_at(self._along(pts[:, self.axis]))
        out = np.full(len(pts), self.outside, dtype=np.uint8)
        b, c = self.plane_axes
        for i in np.unique(k[k >= 0]):
            i = int(i)
            sel = np.flatnonzero(k == i)
            layer = self.layers[i]
            if layer["kind"] == "plate":
                out[sel] = layer["phase"]
            elif layer["kind"] == "tiles":
                tile = self._tiles(layer, pts[sel, b], pts[sel, c])
                out[sel] = np.where(tile, layer["phase"], layer["matrix"])
            else:
                for start in range(0, len(sel), _CHUNK):
                    part = sel[start : start + _CHUNK]
                    q = pts[part].copy()
                    q[:, self.axis] = self._along(q[:, self.axis])
                    out[part] = self._model_phases(i, q, spacing)
        return out

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    # -- discretization -------------------------------------------------------------------

    @staticmethod
    def _centres(grid: Grid) -> list[np.ndarray]:
        """The coordinates of the centres of the voxels of a grid along each axis."""
        return [grid.domain.lower[d] + (np.arange(n) + 0.5) * h
                for d, n, h in zip(range(3), grid.shape, grid.spacing, strict=True)]  # fmt: skip

    def _phases_on(self, grid: Grid) -> np.ndarray:
        a = self.axis
        b, c = self.plane_axes
        centres, fine = self._centres(grid), sampled_spacing(grid)
        out = np.full((grid.shape[a], grid.shape[b], grid.shape[c]), self.outside, np.uint8)
        k = self._layer_at(self._along(np.asarray(centres[a], dtype=float)))
        u, v = np.meshgrid(centres[b], centres[c], indexing="ij")
        for i in np.unique(k[k >= 0]):
            i = int(i)
            planes = np.flatnonzero(k == i)
            layer = self.layers[i]
            if layer["kind"] == "plate":
                out[planes] = layer["phase"]
                continue
            if layer["kind"] == "tiles":
                tile = self._tiles(layer, u, v)
                out[planes] = np.where(tile, layer["phase"], layer["matrix"])[None]
                continue
            step = max(1, _CHUNK // max(1, u.size))
            for start in range(0, len(planes), step):
                group = planes[start : start + step]
                pts = np.empty((len(group), u.shape[0], u.shape[1], 3))
                pts[..., a] = self._along(np.asarray(centres[a], dtype=float)[group])[:, None, None]
                pts[..., b] = u[None]
                pts[..., c] = v[None]
                phases = self._model_phases(i, pts.reshape(-1, 3), fine)
                out[group] = phases.reshape(pts.shape[:3])
        return np.moveaxis(out, 0, a)

    # -- implicit functions ---------------------------------------------------------------

    def _axis_slots(self) -> list[tuple[float, float, int | None]]:
        """The intervals of the axis in order, ``(lower, upper, layer)``: the layers (their
        index) and the box beyond the stack (None); over one period of a periodic box (the
        layers cut to it), over the whole axis otherwise."""
        a = self.axis
        start, end = -np.inf, np.inf
        if self.domain.periodic:
            start = float(self.domain.lower[a])
            end = start + float(self.domain.lengths[a])
        out: list[tuple[float, float, int | None]] = []
        z = start
        for i, (lower, upper) in enumerate(zip(self._lower, self._upper, strict=True)):
            lower, upper = max(float(lower), start), min(float(upper), end)
            if upper <= lower:
                continue
            if lower > z:
                out.append((z, lower, None))
            out.append((lower, upper, i))
            z = upper
        if z < end:
            out.append((z, end, None))
        return out

    def _slot_distance(self, j: int, z: np.ndarray) -> np.ndarray:
        """The signed distance of coordinates along the axis (in the box) to the interval
        ``j`` (negative in it): to an arc of the circle of a periodic box."""
        lower, upper, _ = self._slots[j]
        if not self.domain.periodic:
            return np.maximum(lower - z, z - upper)
        if len(self._slots) == 1:
            return np.full(np.shape(z), -np.inf)
        period = float(self.domain.lengths[self.axis])
        middle = 0.5 * (lower + upper)
        d = np.abs(np.mod(z - middle + 0.5 * period, period) - 0.5 * period)
        return d - 0.5 * (upper - lower)

    def _face_distance(self, j: int, z: np.ndarray) -> np.ndarray:
        """The distance of coordinates along the axis to the lower face of the interval
        ``j`` (of the first one in a periodic box: the face between the last and the first)."""
        face = self._slots[j][0]
        if not self.domain.periodic:
            return np.abs(z - face)
        period = float(self.domain.lengths[self.axis])
        return np.abs(np.mod(z - face + 0.5 * period, period) - 0.5 * period)

    def _pointwise_parts(self) -> dict[int, bool]:
        """Whether the realization of the model of each layer gives the functions of its
        phases at any point."""
        if self._pointwise is None:
            self._pointwise = {i: point_functions(part) for i, part in self.parts.items()}
        return self._pointwise

    def _slot_values(self, j: int, points, z, near, reach: float, phases) -> dict:
        """The functions of ``phases`` in the interval ``j`` at points (``z``: their
        coordinates along the axis, in the box), at the points ``near`` it, +inf at the
        others (+inf alone: the interval has not the phase): -inf in the phase of a plate
        or of the box beyond the stack; the distance to the tiles, and its opposite in
        their joints; the least of the functions of the phases of a model that take the
        phase (its point-wise functions, or the sign of its phases, ``±reach``, for the
        models whose functions are those of grids only)."""
        i = self._slots[j][2]
        out: dict = {k: np.inf for k in phases}
        if i is None or self.layers[i]["kind"] == "plate":
            phase = self.outside if i is None else int(self.layers[i]["phase"])
            if phase in out:
                out[phase] = np.where(near, -np.inf, np.inf)
            return out
        layer = self.layers[i]
        sel = np.flatnonzero(near)

        def put(k: int, values) -> None:
            if k in out:
                if not isinstance(out[k], np.ndarray):
                    out[k] = np.full(len(points), np.inf)
                out[k][sel] = np.minimum(out[k][sel], values)

        if layer["kind"] == "tiles":
            phase, matrix = int(layer["phase"]), int(layer["matrix"])
            if phase == matrix:
                put(phase, -np.inf)
                return out
            b, c = self.plane_axes
            d = self._tile_distance(layer, points[sel, b], points[sel, c])
            put(phase, d)
            put(matrix, -d)
            return out
        q = points[sel].copy()
        q[:, self.axis] = z[sel]
        if not self._pointwise_parts()[i]:
            ph = self._model_phases(i, q)
            for k in phases:
                put(k, np.where(ph == k, -reach, reach))
            return out
        part = self.parts[i]
        if self.domain.periodic:  # the points of its phases (:meth:`_model_phases`)
            q = part.domain.wrap(q)
        table = self._table(i)
        for m, values in functions_at(part, q, reach).items():
            put(int(table[int(m)]), np.asarray(values, dtype=float))
        return out

    def _glue(self, out: dict, j: int, below: dict, above: dict, z, reach: float) -> None:
        """Glue the intervals on both sides of the lower face of the interval ``j`` where
        both have a phase (within half the thinner of them, or ``reach``)."""
        widths = [upper - lower for lower, upper, _ in (self._slots[j - 1], self._slots[j])]
        w = min(0.5 * min(widths), reach)
        d = None
        for k, phi in out.items():
            if not (isinstance(below[k], np.ndarray) and isinstance(above[k], np.ndarray)):
                continue
            if d is None:
                d = self._face_distance(j, z) - w
            np.minimum(phi, np.maximum(np.maximum(below[k], above[k]), d), out=phi)

    def _functions(self, points: np.ndarray, reach: float, phases) -> dict[int, np.ndarray]:
        """The functions of ``phases`` at points (rows), clipped to ``[-reach, reach]``:
        that of each interval of the axis in it, from the layers within ``reach``, and the
        glues along their faces (see the module)."""
        z = self._along(np.asarray(points[:, self.axis], dtype=float))
        out = {k: np.full(len(points), np.inf) for k in phases}
        first = previous = None
        for j in range(len(self._slots)):
            s = self._slot_distance(j, z)
            near = s < reach
            f = self._slot_values(j, points, z, near, reach, phases) if near.any() else None
            if f is not None:
                for k in phases:
                    if isinstance(f[k], np.ndarray):
                        np.minimum(out[k], np.maximum(f[k], s), out=out[k])
                if j > 0 and previous is not None:
                    self._glue(out, j, previous, f, z, reach)
            if j == 0:
                first = f
            previous = f
        wrap = self.domain.periodic and len(self._slots) > 1
        if wrap and first is not None and previous is not None:
            self._glue(out, 0, previous, first, z, reach)
        return {k: np.clip(v, -reach, reach) for k, v in out.items()}

    def implicit_phases(self) -> list[int]:
        """The phases of the sandwich: those of its layers and of the box beyond them."""
        if self._phases is None:
            self._phases = sorted(self.phase_names)
        return list(self._phases)

    @property
    def lipschitz(self) -> float:
        return max([1.0] + [float(getattr(p, "lipschitz", 1.0)) for p in self.parts.values()])

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The functions of the phases at points (see the module): that of each layer in
        it, from the layers within ``reach`` of each point, glued along the faces between
        two layers that both have the phase, clipped to ``[-reach, reach]``; two phases:
        ``{0: -phi, 1: phi}``. NotImplementedError when the model of a layer has no
        point-wise functions."""
        if not all(self._pointwise_parts().values()):
            raise NotImplementedError(
                "sandwich: the model of a layer has no point-wise functions of its phases"
            )
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        binary = self.implicit_phases() == [0, 1]
        phases = [1] if binary else self.implicit_phases()
        out = {k: np.empty(len(pts)) for k in phases}
        for start in range(0, len(pts), _CHUNK):
            chunk = pts[start : start + _CHUNK]
            for k, values in self._functions(chunk, float(reach), phases).items():
                out[k][start : start + len(chunk)] = values
        if binary:
            return {0: -out[1], 1: out[1]}
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of phase 1 at points (:meth:`phase_level_sets_at`)."""
        if 1 not in self.implicit_phases():
            raise NotImplementedError("sandwich: no phase 1")
        return self.phase_level_sets_at(points, reach)[1]

    def _functions_on(self, grid: Grid, phase: int) -> np.ndarray:
        """The function of a phase at the centres of the voxels of a grid (those of
        :meth:`voxelize`), clipped to its band, a group of planes along the axis at a
        time."""
        a = self.axis
        b, c = self.plane_axes
        centres = self._centres(grid)
        clip = band_of(grid)
        out = np.empty((grid.shape[a], grid.shape[b], grid.shape[c]))
        u, v = np.meshgrid(centres[b], centres[c], indexing="ij")
        step = max(1, _CHUNK // max(1, u.size))
        for start in range(0, grid.shape[a], step):
            group = np.arange(start, min(start + step, grid.shape[a]))
            pts = np.empty((len(group), u.shape[0], u.shape[1], 3))
            pts[..., a] = np.asarray(centres[a], dtype=float)[group][:, None, None]
            pts[..., b] = u[None]
            pts[..., c] = v[None]
            values = self._functions(pts.reshape(-1, 3), clip, [phase])[phase]
            out[group] = values.reshape(pts.shape[:3])
        return np.moveaxis(out, 0, a)

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid, clipped to its
        band (:meth:`phase_level_sets_at`; in a layer whose model has its functions on
        grids only, the sign of its phases, ``±band``)."""
        phase = int(phase)
        phases = self.implicit_phases()
        if phase not in phases:
            raise ValueError(f"phase {phase}: the phases of this structure are {phases}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        binary = phases == [0, 1]
        data = self._functions_on(grid, 1 if binary else phase)
        if binary and phase == 0:
            data = -data
        return VoxelImage.from_grid(
            data.astype(np.float32), grid, name="level_set", metadata=self.image_metadata()
        )

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 on a grid."""
        if 1 not in self.implicit_phases():
            raise NotImplementedError("sandwich: no phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- description ----------------------------------------------------------------------

    @property
    def phase_names(self) -> dict[int, str]:
        if self.model is not None:
            return self.model.active_phases()
        return _names(self.layers, self.outside)

    def summary(self) -> dict:
        out: dict = {"n_layers": self.n_layers, "thickness": self.thickness}
        for i, part in self.parts.items():
            out.update({f"layer{i}_{key}": value for key, value in part.summary().items()
                        if isinstance(value, (int, float))})  # fmt: skip
        return out

    def _geometry(self) -> dict:
        return {"axis": self.axis, "outside": self.outside, "layers": self.layers,
                "parts": {str(i): part.to_dict() for i, part in self.parts.items()}}  # fmt: skip

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        parts = {int(i): Microstructure.from_dict(d) for i, d in geometry["parts"].items()}
        return cls(domain, geometry["axis"], geometry["layers"], parts,
                   geometry.get("outside", 0), **kwargs)  # fmt: skip


def _names(layers, outside: int, models: dict | None = None) -> dict[int, str]:
    """The names of the phases of a stack of layers (resolved: with their phases), and of
    the phases of the models of its layers (``models``: their names, by layer) where known:
    the phases of a model that ``phases`` maps are named after its own."""
    names: dict[int, list[str]] = {}

    def add(phase: int, name: str) -> None:
        names.setdefault(int(phase), [])
        if name not in names[int(phase)]:
            names[int(phase)].append(name)

    add(outside, "outside")
    for i, layer in enumerate(layers):
        name, phase, matrix = layer["name"], layer["phase"], layer["matrix"]
        if layer["kind"] in ("plate", "tiles"):
            add(phase, name)
            if layer["kind"] == "tiles":
                add(matrix, f"joints ({name})")
            continue
        mapping = {int(k): int(v) for k, v in (layer.get("phases") or {}).items()}
        own = (models or {}).get(i)
        if own is None:  # the phases of its model unknown: those of the layer and mapped
            add(phase, name)
            add(mapping.get(0, matrix), f"matrix ({name})")
            for k, v in sorted(mapping.items()):
                if k != 0:
                    add(v, f"{name} (phase {k} of its model)")
            continue
        for k, label in sorted(own.items()):
            if k in mapping:
                add(mapping[k], f"{name} ({label})")
            else:
                add(matrix if k == 0 else phase, f"matrix ({name})" if k == 0 else name)
    return {k: ", ".join(v) for k, v in sorted(names.items())}


@register
@dataclass(frozen=True)
class Sandwich(Model):
    """Multi-material sandwich: plates, ceramic tiles, architected cores and fibrous media
    (felts, mats, 2D and 3D weaves) stacked along an axis, armour against impacts and
    projectiles (see the module)."""

    name = "sandwich"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "outside", 1: "first layer"}
    has_level_set: ClassVar[bool] = False
    count_label = "layers"

    layers: tuple = param(
        (), doc="The layers from the lower face up: mappings of their 'thickness' and of "
        "'tiles' (square or hexagonal, with 'tile_size' and 'joint'), a 'model' (a mapping "
        "with its 'type') or a 'fabric' (felt, mat, woven, woven_3d, with the parameters "
        "of its model); 'phase' (default: the rank of the layer from 1), 'matrix' (the "
        "joints or the voids of its model, default 0), 'phases', 'box', 'offset', 'name'",
        kind="json")  # fmt: skip
    axis: int = param(2, doc="The stacking direction (0: x, 1: y, 2: z)", kind="int")
    offset: float = param(0.0, doc="The lower face of the stack above the lower face of the "
                          "box", unit="length")  # fmt: skip
    outside: int = param(0, doc="The phase of the box beyond the stack", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not self.layers:
            raise ValueError("layers: at least one layer")
        if not (math.isfinite(self.offset) and self.offset >= 0.0):
            raise ValueError("offset: a length >= 0")
        _phase(self.outside, "outside")
        normal = []
        for i, layer in enumerate(self.layers):
            spec = _spec(i, layer)
            if spec["kind"] == "model" and isinstance(spec["model"], dict):
                try:
                    model_from_config(spec["model"])
                except ValueError as exc:
                    raise ValueError(f"layers[{i}].model: {exc}") from None
            elif spec["kind"] in FABRICS:
                _fabric_model(i, spec, self.axis, _ANY_PLANE)
            if layer.get("phases") is not None:  # keys as in JSON, the realizations alike
                layer = {**layer, "phases": spec["phases"]}
            if isinstance(layer.get("model"), Model):  # its configuration: JSON
                layer = {**layer, "model": layer["model"].to_config()}
            normal.append(layer)
        object.__setattr__(self, "layers", tuple(normal))

    def _specs(self) -> list[dict]:
        specs = [_spec(i, layer) for i, layer in enumerate(self.layers)]
        for i, spec in enumerate(specs):
            if spec["phase"] is None:
                spec["phase"] = i + 1
        return specs

    def _resolved(self) -> list[dict]:
        """The layers with their phases and positions from the lower face of the stack."""
        out, z = [], 0.0
        for spec in self._specs():
            layer = {k: v for k, v in spec.items() if k not in ("extra", "model", "box")}
            layer.update(lower=z, upper=z + spec["thickness"])
            out.append(layer)
            z += spec["thickness"]
        return out

    @property
    def thickness(self) -> float:
        """The thickness of the stack."""
        return float(sum(_spec(i, layer)["thickness"] for i, layer in enumerate(self.layers)))

    def active_phases(self) -> dict[int, str]:
        models = {}
        for i, spec in enumerate(self._specs()):
            if spec["kind"] in ("plate", "tiles"):
                continue
            try:  # the phases of a felt or a mat do not depend on the length of its fibres
                if spec["kind"] in ("felt", "mat") and "length" not in spec["extra"]:
                    cfg = fabric_config(spec["kind"], self.axis, 1.0, length=1.0, **spec["extra"])
                    models[i] = model_from_config(cfg).active_phases()
                else:
                    models[i] = self.layer_model(i).active_phases()
            except ValueError:  # named by the layer alone
                continue
        return _names(self._resolved(), self.outside, models)

    def layer_model(self, i: int, domain: Domain | None = None) -> Model | None:
        """The model of the layer ``i`` (None for a plate or tiles); that of a felt or a mat
        depends on the plane of the box (``domain``)."""
        spec = self._specs()[i]
        if spec["kind"] == "model":
            model = spec["model"]
            return model if isinstance(model, Model) else model_from_config(model)
        if spec["kind"] not in FABRICS:
            return None
        if spec["kind"] in ("felt", "mat") and domain is None and "length" not in spec["extra"]:
            raise ValueError(f"layers[{i}]: the fibres of a {spec['kind']} span a share of "
                             "the plane of the box: give the domain")  # fmt: skip
        edge = _plane_edge(domain, self.axis) if domain is not None else 1.0
        return _fabric_model(i, spec, self.axis, edge)

    def generate(self, domain: Domain, seed: SeedLike = None) -> SandwichStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        specs = self._specs()
        n = sum(spec["kind"] not in ("plate", "tiles") for spec in specs)
        if seed_info is not None:  # children of the seed sequence: reproducible
            seeds = list(seed_from_description(seed_info).spawn(n))
        else:
            seeds = list(rng.spawn(n))
        a = self.axis
        lower = float(domain.lower[a]) + float(self.offset)
        layers, parts = [], {}
        for i, (spec, layer) in enumerate(zip(specs, self._resolved(), strict=True)):
            layer["lower"] += lower
            layer["upper"] += lower
            if spec["kind"] == "tiles":
                _check_whole_tiles(domain, a, spec, i)
            elif spec["kind"] != "plate":
                box = spec["box"]
                if box is None:
                    box = spec["thickness"]
                    if spec["kind"] in ("felt", "mat"):
                        box = max(box, _plane_edge(domain, a))
                sub = _slab(domain, a, layer["lower"], layer["upper"], box)
                model = self.layer_model(i, domain)
                try:
                    parts[i] = model.generate(sub, seeds.pop(0))
                except ValueError as exc:
                    raise ValueError(f"layers[{i}] ({spec['kind']}): {exc}") from None
            layers.append(layer)
        return SandwichStructure(domain, a, layers, parts, self.outside, model=self,
                                 seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float:
        return float(len(self.layers))

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The thickness of the stack and the share of each phase in it (``fraction_k``),
        when every layer gives its own: plates, tiles (:func:`tile_fraction`), the models
        of two phases whose theory gives their volume fraction; and the volume fraction of
        the phase 1 in the box (``domain``) or in the stack."""
        specs = self._specs()
        total = sum(spec["thickness"] for spec in specs)
        out: dict[str, float] = {"thickness": total}
        shares: dict[int, float] = {}

        def add(phase: int, value: float) -> None:
            shares[phase] = shares.get(phase, 0.0) + value

        for i, spec in enumerate(specs):
            t = spec["thickness"]
            if spec["kind"] == "plate":
                add(spec["phase"], t)
            elif spec["kind"] == "tiles":
                f = tile_fraction(spec["tile_size"], spec["joint"])
                add(spec["phase"], t * f)
                add(spec["matrix"], t * (1.0 - f))
            else:
                if spec["phases"]:
                    return out
                try:
                    model = self.layer_model(i, domain)
                except ValueError:
                    return out
                sub = None
                if domain is not None:
                    box = spec["box"] or t
                    if spec["kind"] in ("felt", "mat") and spec["box"] is None:
                        box = max(t, _plane_edge(domain, self.axis))
                    sub = _slab(domain, self.axis, 0.0, t, box)
                value = _solid_fraction(model, sub)
                if value is None:
                    return out
                add(spec["phase"], t * value)
                add(spec["matrix"], t * (1.0 - value))
        for phase, value in sorted(shares.items()):
            out[f"fraction_{phase}"] = value / total
        if domain is None:
            out["volume_fraction"] = shares.get(1, 0.0) / total
            return out
        length = float(domain.lengths[self.axis])
        if self.offset + total <= length * (1.0 + 1e-12):
            out["volume_fraction"] = shares.get(1, 0.0) / length
        return out
