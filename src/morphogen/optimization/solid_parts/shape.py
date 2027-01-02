"""The final shape of a design (:mod:`morphogen.optimization.solid_parts`): its CAD body
corrected until its own stresses, on a fine mesh, keep their limits.

The voxels of an optimization do not resolve the peaks of the stresses at the surface of the part,
and the body drawn from them has corners and rims that they know nothing of. :func:`shape_design`
therefore works on the body alone, as a manufacturer would rework it, in rounds:

1. the CAD body is written (:func:`~morphogen.optimization.solid_parts.cad.write_design`): its inner
   corners rounded, its flakes taken off, the folds of its triangles ironed out;
2. it is meshed from its file, its faces named again by the zones, and solved
   (:meth:`~morphogen.optimization.solid_parts.body.DesignBody.check`);
3. where its stresses pass :data:`AIM` of the limits, its surface moves outwards, as a tree grows
   (C. Mattheck, S. Burkhardt, *International Journal of Fatigue* 12 (1990) 185): in the valleys
   the fillet widens, up to the radius of a ball of :data:`BALL` voxels, and elsewhere the part
   thickens by :data:`GAIN` voxels for a stress twice the limit, from :data:`FIRST` to :data:`MOST`
   at once; within :data:`REACH` voxels of the peak. With ``trim``, the surface goes back where the
   stresses stay under :data:`COLD` of the limits and the part is thick enough.

A body that keeps the limits is meshed again with **smaller elements**, smaller still around its
largest stresses, and solved again: a single mesh can miss a peak on the rim of a bore. The next
round starts from the two meshes when the second one finds some. The lightest body that keeps the
limits on both is the result, or the one that misses them the least. An edge that a void zone cuts
is where it must be: only its ``round`` makes it blunt.

The body is a function of the points of space: the distance to its surface, known at the centres of
the voxels. What moves the surface is added to it, and the distance measured again.
"""

from __future__ import annotations

import copy
import logging
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from morphogen.optimization.solid_parts.body import DesignBody
from morphogen.optimization.solid_parts.cad import _distance, write_design
from morphogen.optimization.solid_parts.optimizer import _by_case

__all__ = ["ShapedDesign", "shape_design"]

log = logging.getLogger("morphogen")

#: The ball that rounds the valleys where the stresses are too large, in voxels
BALL = 2.5
#: How far the part thickens for a stress twice its limit, in voxels
GAIN = 1.5
#: How far it does in a round where a stress passes its limit, at the least and at the most
FIRST, MOST = 0.05, 0.4
#: The distance from a peak where nothing moves any more, in voxels
REACH = 3.0
#: The share of the stresses allowed that the corrections aim at: another surface in triangles, or
#: another mesh, moves the largest ones by a few per cent
AIM = 0.95
#: The share of its limit under which a stress lets the surface go back
COLD = 0.5
#: The elements on the bores, and around the largest stresses of the second mesh, in those elsewhere
NEAR = 0.5
#: The stresses, in limits, whose faces have these smaller elements in the second mesh
HIGH = 0.85
#: How far from the surface the distance is exact, in voxels
_BAND = 5
#: The sizes of the triangles of the CAD body, in those asked for, tried one after the other when a
#: cut of the CAD kernel or a mesh of it fails
_SIZES = (1.0, 0.9, 1.1, 0.8)


@dataclass
class ShapedDesign:
    """A shaped design (:func:`shape_design`): the ``path`` of its CAD body, its smooth ``body``,
    whether it ``passed`` (its ``stresses``, the largest of the two meshes, by case, under their
    ``limits``), its ``mass`` (its volume without a density), its checks on the first mesh
    (``checked``) and on the finer one (``confirmed``; None when the first already missed), and
    what each of the ``rounds`` gave, with the ``place`` of its largest stress, and the
    ``buckling`` of the body by case, when it is asked for."""

    path: Path
    body: DesignBody
    limits: dict
    mass: float
    stresses: dict
    checked: dict
    confirmed: dict | None
    rounds: list = field(default_factory=list)
    buckling: dict | None = None

    @property
    def passed(self) -> bool:
        return self.confirmed is not None and _worst(self.stresses, self.limits) <= 1.0

    def summary(self) -> dict:
        return {"design": str(self.path), "passed": self.passed, "limits": self.limits,
                "mass": self.mass, "stresses": self.stresses, "checked": self.checked,
                "confirmed": self.confirmed, "rounds": self.rounds,
                **({} if self.buckling is None else {"buckling": self.buckling})}  # fmt: skip


def _worst(stresses: dict, limits: dict) -> float:
    return max(stresses[name] / cap for name, cap in limits.items())


def _edge(body: DesignBody) -> float:
    return float(np.cbrt(body.part.voxel))


def _centres(part) -> np.ndarray:
    axes = [o + (np.arange(n) + 0.5) * h
            for n, h, o in zip(part.shape, part.spacing, part.origin, strict=True)]  # fmt: skip
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def _measured(part, values, shifts=()) -> np.ndarray:
    """The distance to the surface where some ``values`` at the centres of the voxels are zero,
    positive where they are; or to that surface once it has moved by some ``shifts`` (voxels), one
    after the other, outwards when positive. The part goes on beyond its box."""
    from morphogen.domain import Domain, Grid

    edge = float(np.cbrt(part.voxel))
    values = -np.pad(values, _BAND, mode="edge")
    size = np.asarray(part.spacing) * values.shape
    grid = Grid(Domain(size=tuple(size), origin=(0.0, 0.0, 0.0), periodic=False), values.shape)
    for shift in (*shifts, 0.0):
        values = _distance(values, grid, _BAND) - shift * edge
    inner = slice(_BAND, -_BAND)
    return -values[inner, inner, inner]


def _with_field(body: DesignBody, values) -> DesignBody:
    """The body of a design with other values at the centres of its voxels: the distances to its
    surface, positive within."""
    out = copy.copy(body)
    out._field, out._level = values, 0.0
    return out


def _as_distance(body: DesignBody) -> DesignBody:
    """A body whose function is a distance, the solid zones at its start part of it."""
    part = body.part
    values = body._field - body._level
    centres = _centres(part).reshape(-1, 3)
    for k, sides in body._shapes:
        if any(not z.material for z in part.zones[: k + 1]):
            break
        values = np.maximum(values, -body._zone(sides, centres).reshape(part.shape))
    return _with_field(body, _measured(part, np.clip(values, -2.0 * _edge(body), np.inf)))


def _reshaped(body: DesignBody, points, ratios, trim: float, least: float) -> DesignBody:
    """The body once its surface has moved by the stresses at its ``points``, given as ``ratios``
    to those allowed (see the module)."""
    part, edge = body.part, _edge(body)
    values = body._field
    near = np.abs(values) < (REACH + 1.0) * edge
    centres = _centres(part)[near]
    if not len(centres):  # the zones alone make its surface
        return body
    move = np.zeros(len(centres))
    hot = ratios > 1.0
    if hot.any():
        away, which = _neighbours(points[hot], centres, REACH * edge)
        there = np.isfinite(away)
        share = np.where(there, 1.0 - (np.where(there, away, 0.0) / (REACH * edge)) ** 2, 0.0)
        over = ratios[hot][np.where(there, which, 0)] - 1.0
        rise = (share * np.clip(GAIN * over, FIRST, MOST) * edge).max(axis=1)
        rounded = _measured(part, values, (BALL, -BALL))[near] - values[near]
        filled = (share * np.minimum(10.0 * over, 1.0)).max(axis=1) * np.maximum(rounded, 0.0)
        move = np.maximum(rise, filled)
    if trim > 0:
        away, which = _neighbours(points, centres, REACH * edge)
        there = np.isfinite(away)
        largest = np.where(there, ratios[np.where(there, which, 0)], 0.0).max(axis=1)
        cold = np.clip(1.0 - largest / COLD, 0.0, 1.0) * there.any(axis=1)
        half = ndimage.maximum_filter(values, size=5)[near]  # of the thickness of the member
        cold *= half - trim * edge > max(0.5 * least, edge)
        move = np.where(move > 0.0, move, -trim * edge * cold)
    moved = np.zeros(part.shape)
    moved[near] = move
    moved = ndimage.gaussian_filter(moved, 0.5, mode="nearest")
    for a in body.design.optimization.symmetry:
        moved = np.maximum(moved, np.flip(moved, "xyz".index(a)))
    return _with_field(body, _measured(part, values + moved))


def _neighbours(points, centres, reach: float):
    """The points within ``reach`` of some ``centres``, 64 at most: their distances (infinite
    without one) and their numbers."""
    count = min(64, len(points))
    away, which = cKDTree(points).query(centres, k=count, distance_upper_bound=reach)
    return away.reshape(len(centres), -1), which.reshape(len(centres), -1)


class _Unmeshed(RuntimeError):
    """A body that the CAD kernel does not cut, or that cannot be meshed."""


@contextmanager
def _kernel():
    """The errors of gmsh, which have no class of their own, made :class:`_Unmeshed`."""
    try:
        yield
    except Exception as error:
        raise _Unmeshed(str(error)) from error


class _Shaping:
    """The bodies of the rounds, written, meshed and solved."""

    def __init__(self, limits: dict, element: float, finer: float, solver: str, options: dict):
        self.limits, self.element, self.finer = limits, element, finer
        self.solver, self.options = solver, options

    def round(self, body: DesignBody, folder: Path, margin: float) -> dict:
        """A body written and solved, on two meshes when it keeps its limits on the first."""
        from morphogen.io.cad import read_cad

        for n, share in enumerate(_SIZES):
            path = folder / f"{len(list(folder.iterdir()))}.brep"
            try:
                options = {**self.options, "size": share * self.options["size"]}
                with _kernel():
                    write_design(body, path, iron=True, **options)
                    cad = read_cad(path, unit=self.options["unit"])
                checked, points, ratios, high = self.solved(body, cad)
                stresses, confirmed = dict(checked["stresses"]), None
                if _worst(stresses, self.limits) <= 1.0 - margin:
                    confirmed, others, more, _ = self.solved(body, cad, high)
                    points, ratios = np.vstack([points, others]), np.concatenate([ratios, more])
                    stresses = {k: max(s, confirmed["stresses"][k]) for k, s in stresses.items()}
                break
            except _Unmeshed as error:
                if n + 1 == len(_SIZES):
                    raise
                log.warning("the body in triangles of %.3g is left: %s", options["size"], error)
        return {"path": path, "mass": cad.volume * (body.part.density or 1.0), "body": body,
                "stresses": stresses, "checked": checked, "confirmed": confirmed,
                "points": points, "ratios": ratios}  # fmt: skip

    def bores(self, body: DesignBody, cad) -> list:
        """The faces of a CAD body that are those of a zone."""
        corners = np.asarray(cad.surface.vertices)[np.asarray(cad.surface.faces)]
        points, far = corners.reshape(-1, 3), np.full(len(corners), np.inf)
        for _, sides in body._shapes:
            values = np.abs(body._zone(sides, points)).reshape(-1, 3).max(axis=1)
            far = np.minimum(far, values)
        on = far < 1e-3 * _edge(body)
        ids = np.asarray(cad.face_ids)
        return [k for k in cad.faces if k in set(ids[on].tolist()) - set(ids[~on].tolist())]

    def mesh(self, body: DesignBody, cad, high=None):
        """The mesh of a CAD body; ``high``: the faces of the largest stresses on the first one, for
        the second."""
        from morphogen.io.cad import mesh_cad

        size = self.element if high is None else self.finer * self.element
        small = [*self.bores(body, cad), *(high or [])]
        sizes = [(sorted(set(small)), NEAR * size)] if small else []
        with _kernel():
            mesh = mesh_cad(cad, size=size, order=2, curvature=0, sizes=sizes)
        mesh.mesh.phase[:] = 0  # one solid, in several pieces or not
        return mesh

    def buckling(self, body: DesignBody, path: Path) -> dict:
        """The buckling of the body of a CAD file, by case."""
        from morphogen.io.cad import read_cad

        mesh = self.mesh(body, read_cad(path, unit=self.options["unit"])).mesh
        return body._solved(body._named(mesh, _edge(body)), self.solver, True)[0]["buckling"]

    def solved(self, body: DesignBody, cad, high=None):
        """The check of a body on the mesh of its CAD file, the nodes of its surface and their
        stresses as shares of the limits, and the faces with the largest; ``high``: these faces, of
        the first mesh, for the second one."""
        mesh = self.mesh(body, cad, high)
        checked, fields, counted = body._solved(body._named(mesh.mesh, _edge(body)), self.solver)
        ratios = np.max([fields[f"von_mises_{name}"] / cap for name, cap in self.limits.items()],
                        axis=0)  # fmt: skip
        ratios = np.where(counted, ratios, 0.0)
        nodes = np.unique(mesh.faces)
        most = ratios[mesh.faces].max(axis=1)
        high = np.unique(mesh.face_ids[most > HIGH * ratios.max()]).tolist()
        return checked, mesh.mesh.nodes[nodes], ratios[nodes], high


def shape_design(design, path, *, limits: dict | float | None = None, margin: float = 0.02,
                 rounds: int = 6, trim: float = 0.0, size: float | None = None,
                 element: float | None = None, finer: float = 0.7, skin: float | None = None,
                 fillet: float | None = None, least: float = 0.0, mesher: str = "auto",
                 solver: str = "auto", buckling: bool = False,
                 unit: str = "millimeter") -> ShapedDesign:  # fmt: skip
    """The CAD body of a stiffness ``design`` (:class:`~morphogen.optimization.solid_parts.
    SolidPartDesign`) in the file ``path`` (STEP, IGES or BREP), corrected until its stresses keep
    their ``limits`` (by case, or one for all; those of the design by default) by a ``margin``, a
    share of them, on two meshes (see the module): a :class:`ShapedDesign`. ``rounds``: how many
    corrections, at most; ``trim``: how far the surface goes back where the stresses are small, in
    voxels, in the first round, and less in each of the next (0: nowhere). ``element``: the largest
    elements of the first mesh (two voxels by default), ``finer`` the share of them in the second.
    ``size``, ``skin``, ``fillet`` (a voxel by default), ``least``, ``mesher`` and ``unit`` are
    those of :func:`~morphogen.optimization.solid_parts.cad.write_design`; ``buckling``: the
    buckling factors of the body that is kept, by case (the corrections do not follow them)."""
    body = design if isinstance(design, DesignBody) else design.body
    part, edge, path = body.part, _edge(body), Path(path)
    if limits is None:
        limits = body.design.optimization.limits.get("stress")
        if limits is None:
            raise ValueError("limits: the stresses allowed (the design has none)")
    limits = _by_case("limits", limits, part.case_names)
    if not 0 <= margin < 1 or not 0 < finer < 1 or rounds < 0 or trim < 0:
        raise ValueError("margin: from 0 to 1; finer: between 0 and 1; rounds, trim: zero or more")
    options = {"size": 1.5 * edge if size is None else float(size), "skin": skin,
               "fillet": edge if fillet is None else float(fillet), "least": least,
               "mesher": mesher, "unit": unit}  # fmt: skip
    work = _Shaping(limits, 2.0 * edge if element is None else float(element), finer, solver,
                    options)  # fmt: skip
    best, tried = None, []
    body = _as_distance(body)
    with tempfile.TemporaryDirectory() as folder:
        for k in range(rounds + 1):
            found = work.round(body, Path(folder), margin)
            worst = _worst(found["stresses"], limits)
            place = found["points"][int(np.argmax(found["ratios"]))].tolist()
            tried.append({"mass": found["mass"], "stresses": found["stresses"], "place": place,
                          "confirmed": found["confirmed"] is not None})  # fmt: skip
            log.info("round %d: %.5g, the largest stress %.3g of its limit at (%.5g, %.5g, %.5g)%s",
                     k, found["mass"], worst, *place,
                     " on two meshes" if found["confirmed"] else "")  # fmt: skip
            kept = worst <= 1.0 - margin  # (then on both)
            rank = (0.0 if kept else worst - 1.0 + margin, found["mass"])
            if best is None or rank < best[0]:
                best = (rank, found)
            if k == rounds or (kept and not trim):
                break
            less = trim * (1.0 - (k + 1) / rounds)  # the last round only mends
            ratios = found["ratios"] / (AIM * (1.0 - margin))
            body = _reshaped(body, found["points"], ratios, less, least)
        found = best[1]
        _converted(found["path"], path)
        bent = work.buckling(found["body"], found["path"]) if buckling else None
    return ShapedDesign(path, found["body"], limits, found["mass"], found["stresses"],
                        found["checked"], found["confirmed"], tried, bent)  # fmt: skip


def _converted(source: Path, path: Path) -> None:
    """The solid of a CAD file in millimetres written in the format of another."""
    from morphogen.io.cad import _finish_step, _import, _session, _write_shapes

    with _session("morphogen_shape") as session:
        _import(session, source, "MM")
        _write_shapes(session, path)
    if path.suffix.lower() in (".step", ".stp"):
        _finish_step(path, "millimeter", path.stem)
