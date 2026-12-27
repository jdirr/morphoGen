"""The mesh of a part made of grains: conforming to the grain boundaries and to the CAD faces
of the part, each element in one grain.

The grains of a part are the cells of a tessellation (Voronoi, or Laguerre with weights) cut
by its surface. The cells are polyhedra, known exactly
(:meth:`~morphogen.models.tessellation.Tessellation.cell_complex`); the surface is that of the
CAD file, curved. :func:`grain_mesh` gives their facets to the CAD kernel (OpenCASCADE, through
gmsh), which cuts the solids of the part along them: each piece of a solid in a cell is a
solid of its own, that shares its faces with its neighbours. gmsh meshes the pieces, with
4-node elements or 10-node ones curved on the CAD faces. The faces of the part keep their
numbers, so that the conditions of an analysis act on them as on the part without grains.

The volume of each piece lies in one cell, which is convex: the grain of a piece is that of its
centroid. The size of the elements follows that of the grains (``per_diameter`` elements
across each), or is given. The short edges and the small facets that a tessellation has make
a few flat elements next to them (one in a few hundred has a quality below 0.1).

The cut by the CAD kernel takes 4 s for 180 grains, 21 s for 600; a part known by its
triangles only (STL) has no CAD faces to cut.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen.domain import Domain
from morphogen.mesh.tetra import TetMesh

log = logging.getLogger("morphogen")

__all__ = ["PER_DIAMETER", "grain_mesh", "grains_at"]

#: The elements across the diameter of a grain, by default
PER_DIAMETER = 4.0


def grains_at(points, seeds, weights=None) -> np.ndarray:
    """The grain of each point (n x 3): that of the nearest seed, or with ``weights`` of the
    least power distance ``|x - s|² - w``."""
    s = np.asarray(seeds, dtype=float).reshape(-1, 3)
    x = np.asarray(points, dtype=float).reshape(-1, 3)
    if weights is not None:  # the nearest in four dimensions
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.shape != (len(s),):
            raise ValueError(f"weights: one for each of the {len(s)} seeds")
        s = np.column_stack([s, np.sqrt(w.max() - w)])
        x = np.column_stack([x, np.zeros(len(x))])
    return cKDTree(s).query(x, workers=settings.workers())[1]


def _facets(occ, seeds, weights, lower, upper, scale: float) -> list:
    """The facets between the cells of the seeds in a box, as plane surfaces of the model."""
    from morphogen.models.tessellation import Tessellation

    lengths = tuple((upper - lower).tolist())
    cells = Tessellation(
        Domain(lengths, origin=tuple(lower.tolist()), periodic=False), seeds, weights
    )
    cx = cells.cell_complex()
    points: dict[int, int] = {}
    lines: dict[tuple[int, int], int] = {}

    def line(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in lines:
            for v in key:
                if v not in points:
                    points[v] = occ.addPoint(*(cx.vertices[v] / scale).tolist())
            lines[key] = occ.addLine(points[key[0]], points[key[1]])
        return lines[key]

    out = []
    for loop, side in zip(cx.facets, cx.facet_box, strict=True):
        if side == 0 and len(loop) > 2:
            ring = [int(v) for v in loop]
            edges = [line(a, b) for a, b in zip(ring, ring[1:] + ring[:1], strict=True)]
            out.append((2, occ.addPlaneSurface([occ.addCurveLoop(edges)])))
    return out


def _points_of(gmsh, face: int) -> np.ndarray:
    """A few points inside a face of the model (n x 3)."""
    model = gmsh.model
    low, high = (np.asarray(b, dtype=float) for b in model.getParametrizationBounds(2, face))
    for n in (5, 11, 25, 60, 150):  # a thin piece fills little of the box of its parameters
        t = (np.arange(n) + 0.5) / n
        uv = np.stack(np.meshgrid(*(low + (high - low) * t[:, None]).T, indexing="ij"), axis=-1)
        inside = [p for p in uv.reshape(-1, 2) if model.isInside(2, face, p.tolist(), True)]
        if len(inside) >= 3 or (inside and n == 150):
            chosen = np.array(inside)[np.linspace(0, len(inside) - 1, 3).astype(int)]
            return np.asarray(model.getValue(2, face, chosen.ravel().tolist())).reshape(-1, 3)
    return np.empty((0, 3))


def _faces_of(
    gmsh, pieces, solid_of, originals: dict, areas: dict, tolerance: float
) -> dict[int, int]:
    """The CAD face on which each face around the ``pieces`` lies, those between two grains of a
    solid (``solid_of`` each piece) left out. ``originals``: the copy of each CAD face in the
    model, ``areas`` those of the CAD faces, that their pieces must make up. (The map that gmsh
    returns with the fragments is not used: that of gmsh 4 gives some faces the number of
    others.)"""
    model = gmsh.model
    boxes = {f: np.asarray(model.getBoundingBox(2, c)) for f, c in originals.items()}
    around: dict[int, list] = {}
    for t, solid in zip(pieces, solid_of, strict=True):
        for _, f in model.getBoundary([(3, t)], oriented=False):
            around.setdefault(f, []).append(solid)
    out: dict[int, int] = {}
    found = dict.fromkeys(originals, 0.0)
    for f, sides in around.items():
        if len(sides) > len(set(sides)):  # between two grains
            continue
        area = model.occ.getMass(2, f)
        x = _points_of(gmsh, f)
        for k, box in boxes.items():
            if not len(x) or np.any(x < box[:3] - tolerance) or np.any(x > box[3:] + tolerance):
                continue
            near, _ = model.getClosestPoint(2, originals[k], x.ravel().tolist())
            if np.abs(np.asarray(near) - x.ravel()).max() > tolerance:
                continue
            if model.isInside(2, originals[k], list(near)) == len(x):
                out[f] = k
                found[k] += area
                break
        else:
            if len(sides) == 1:
                raise RuntimeError(
                    "grain_mesh: a face of the cut part on none of its CAD faces; heal the "
                    "part in its CAD program, or change the seed of the grains"
                )
    wrong = [k for k, a in found.items() if abs(a - areas[k]) > 1e-4 * areas[k]]
    if wrong:
        raise RuntimeError(
            f"grain_mesh: the pieces of the CAD faces {wrong} do not make them up; heal the "
            "part in its CAD program, or change the seed of the grains"
        )
    return out


def grain_mesh(
    part,
    grains,
    *,
    orientations=None,
    weights=None,
    size: float | None = None,
    per_diameter: float = PER_DIAMETER,
    order: int = 1,
    curvature: int = 12,
    optimize: bool = True,
    threads: int | None = None,
):
    """The mesh of a part of grains (:class:`~morphogen.io.cad.CadMesh`, see the module), each
    element knowing its grain (``mesh.cell``) and the grains their ``orientations`` (Bunge's
    angles in degrees).

    ``part``: the part read from its CAD file (:class:`~morphogen.io.cad.CadBody`, or a
    :class:`~morphogen.io.cad.CadMesh` of it). ``grains``: the seeds of the grains (n x 3), or
    :class:`~morphogen.structures.grains.PartGrains` with their orientations; ``weights`` those
    of a Laguerre tessellation. ``size``: the largest element (by default the diameter of
    each grain over ``per_diameter``); ``order``: 4-node (1) or 10-node (2) elements, the
    latter curved on the CAD faces; ``curvature``: the elements along a turn of a curved face;
    ``optimize``: the elements improved; ``threads``: those of the mesher."""
    from morphogen.io.cad import (
        CadMesh,
        _labelled_faces,
        _open_cad,
        _session,
        _silenced,
        _volume_mesh,
    )

    if order not in (1, 2):
        raise ValueError("order: 1 (4-node tetrahedra) or 2 (10-node tetrahedra)")
    body = getattr(part, "body", part)
    if body.kind != "brep":
        raise ValueError(
            "grain_mesh: a part read from a CAD file (STEP, IGES, BREP): the faces "
            "of a triangle mesh cannot be cut by the grains"
        )
    if hasattr(grains, "seeds"):
        orientations = grains.orientations if orientations is None else orientations
        grains = grains.seeds
        if grains is None:
            raise ValueError("grain_mesh: grains with the seeds of their cells")
    seeds = np.asarray(grains, dtype=float).reshape(-1, 3)
    if orientations is not None:
        orientations = np.asarray(orientations, dtype=float).reshape(-1, 3)
        if len(orientations) != len(seeds):
            raise ValueError(
                f"orientations: one for each of the {len(seeds)} grains, got {len(orientations)}"
            )
    if size is not None and not float(size) > 0.0:
        raise ValueError("size: positive")
    if not float(per_diameter) > 0.0:
        raise ValueError("per_diameter: positive")
    t0 = time.perf_counter()
    lower, upper = (np.asarray(b, dtype=float) for b in body.bounds)
    margin = 0.05 * float((upper - lower).max())  # (the faces of the box off those of the part)
    with _session("morphogen_grains") as session:
        gmsh = session.gmsh
        occ = gmsh.model.occ
        opts = body.options
        scale = _open_cad(session, body.path, opts["unit"], opts["file_unit"])["scale"]
        solids = sorted(t for _, t in gmsh.model.getEntities(3))
        faces = sorted(t for _, t in gmsh.model.getEntities(2))
        session.number("Geometry.OCCParallel", 1)
        areas = {f: occ.getMass(2, f) for f in faces}
        masses = [occ.getMass(3, v) for v in solids]
        with _silenced():
            copies = [t for _, t in occ.copy([(2, f) for f in faces])]
            facets = _facets(occ, seeds, weights, lower - margin, upper + margin, scale)
            _, made = occ.fragment([(3, v) for v in solids], facets)
            occ.synchronize()
        pieces, solid_of = [], []
        for k, found in enumerate(made[: len(solids)]):
            tags = sorted(t for d, t in found if d == 3)
            pieces += tags
            solid_of += [k] * len(tags)
            if abs(sum(occ.getMass(3, t) for t in tags) - masses[k]) > 1e-4 * masses[k]:
                raise RuntimeError(
                    f"grain_mesh: the CAD kernel lost a part of the solid {k + 1}; change the "
                    "seed of the grains, or heal the part in its CAD program"
                )
        tolerance = 1e-6 * float((upper - lower).max()) / scale
        originals = dict(zip(faces, copies, strict=True))
        number = _faces_of(gmsh, pieces, solid_of, originals, areas, tolerance)
        # the copies, and the facets outside the part, bound no solid (they leave the model of the
        # mesher alone: the CAD kernel takes longer to drop them than to cut the part)
        gmsh.model.removeEntities(
            [e for e in gmsh.model.getEntities(2) if not len(gmsh.model.getAdjacencies(*e)[0])],
            recursive=True,
        )
        cut = time.perf_counter() - t0
        centroids = np.array([occ.getCenterOfMass(3, t) for t in pieces]) * scale
        volumes = np.array([occ.getMass(3, t) for t in pieces]) * scale**3
        cell_of = grains_at(centroids, seeds, weights)
        # the sizes: at the vertices of each piece, that of its grain
        total = np.bincount(cell_of, volumes, len(seeds))
        across = np.cbrt(6.0 * total / math.pi) / float(per_diameter)
        near: dict[int, float] = {}
        for t, g in zip(pieces, cell_of, strict=True):
            h = float(across[g]) if size is None else float(size)
            for d, v in gmsh.model.getBoundary([(3, t)], recursive=True):
                if d == 0:
                    near[v] = min(near.get(v, math.inf), h)
        for v, h in near.items():
            gmsh.model.mesh.setSize([(0, v)], h / scale)
        largest = max(near.values())
        session.number("Mesh.MeshSizeMax", largest / scale)
        session.number("Mesh.MeshSizeFromPoints", 1)
        session.number("Mesh.MeshSizeExtendFromBoundary", 1)
        session.number("Mesh.MeshSizeFromCurvature", int(curvature))
        session.number("Mesh.MeshSizeMin", 0.1 * min(near.values()) / scale)
        session.number("Mesh.ElementOrder", order)
        session.number("Mesh.SecondOrderLinear", 0)
        session.number("Mesh.Optimize", 1 if optimize else 0)
        session.number("Mesh.OptimizeNetgen", 1 if optimize else 0)
        session.number("Mesh.HighOrderOptimize", 1 if (optimize and order == 2) else 0)
        if threads:
            session.number("General.NumThreads", int(threads))
        with _silenced():
            gmsh.model.mesh.generate(3)
        nodes, elements, piece, used = _volume_mesh(gmsh, pieces, order)
        nodes = nodes * scale
        cell = np.asarray(cell_of)[piece]
        mesh = TetMesh(
            nodes=nodes,
            elements=elements,
            phase=np.asarray(solid_of)[piece],
            lower=nodes.min(axis=0),
            upper=nodes.max(axis=0),
            periodic=False,
            cell=cell,
            orientations=orientations,
            metadata={
                "source": str(body.source or body.path),
                "unit": body.unit,
                "solids": [s.name for s in body.solids],
                "grains": len(seeds),
                "size": largest,
            },
        )
        if order == 2 and mesh.min_jacobian() <= 0.0:
            raise RuntimeError(
                "curved 10-node elements of non-positive Jacobian: mesh with a "
                "smaller size or order 1"
            )
        found, ids, owner, side = _labelled_faces(gmsh, mesh, used, number)
    mesh.metadata["cut_s"] = round(cut, 3)
    mesh.metadata["meshing_s"] = round(time.perf_counter() - t0, 3)
    log.info(
        "grain_mesh: %d pieces of %d grains, %d elements in %.1f s",
        len(pieces),
        len(np.unique(cell)),
        mesh.n_elements,
        mesh.metadata["meshing_s"],
    )
    numbers = np.array([number[int(i)] for i in np.unique(ids)])
    ids = numbers[np.searchsorted(np.unique(ids), ids)]
    return CadMesh(mesh=mesh, faces=found, face_ids=ids, elements=owner, sides=side, body=body)
