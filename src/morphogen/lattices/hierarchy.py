"""Hierarchical strut structures for :mod:`morphogen.lattices.buckling`, with the levels of
their members, so that the buckling of each mode is given to one level (theory.md §218).

**Nested lattices.** :func:`nested_lattice` replaces each strut of a lattice (level 0, as
in §137) by a lattice beam (:class:`LatticeBeam`: a prism of cells of one family along the
strut, square in section), and the struts of these by lattice beams in turn for a deeper
hierarchy. The end faces of a lattice beam are welded to the node it joins: the nodes of
each face move with it as a rigid body (a rigid joint), a short ``gap`` from it so that
the beams that meet at a node do not overlap. Its members are those of the structure as a
whole, the struts of each level (``level-0 struts``, the lattice beams that replace the
struts of the lattice; ``level-1 struts`` inside them, ...) and the solid struts.

**Fractal frames.** :func:`fractal_column` builds a frame of generation ``G`` between two
nodes, those of :class:`~morphogen.models.hierarchical.HierarchicalLattice` (Rayneau-
Kirkhope, Mao & Farr 2012): a column of octahedra whose compressed edges are frames of
generation ``G − 1``, down to tubes. Its members are the column as a whole, the frames of
each generation from ``G − 1`` down to 1, and the tubes; the joints of the tubes are rigid
(shared nodes).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from morphogen.lattices.analysis import strut_materials
from morphogen.lattices.buckling import Level, StrutFrame, as_frame, end_faces, longest_axis

__all__ = ["LatticeBeam", "fractal_column", "lattice_beam", "nested_lattice"]


@dataclass(frozen=True)
class LatticeBeam:
    """The lattice beam that replaces each strut of a level: cells of ``family`` (one of
    :data:`~morphogen.lattices.structure.CELLS`), ``cells`` of them along it and
    ``across`` across it (a square section), its struts of ``radius`` times the width of a
    cell, a ``gap`` of that many widths of the beam between each of its ends and the node
    it joins (a rigid joint), and the ``name`` of the level of these beams (by default
    ``level-k struts``)."""

    family: str = "octet"
    cells: int = 6
    across: int = 1
    radius: float = 0.08
    gap: float = 0.5
    name: str | None = None

    def __post_init__(self):
        if int(self.cells) < 1 or int(self.across) < 1:
            raise ValueError("LatticeBeam: at least one cell along and across")
        if not 0.0 < float(self.radius) < 0.5:
            raise ValueError("LatticeBeam: a radius of the struts in (0, 0.5) of a cell")
        if float(self.gap) < 0.0:
            raise ValueError("LatticeBeam: a gap of zero or more")

    def cell_size(self, length: float) -> float:
        """The width of a cell of the beam that replaces a strut of ``length``."""
        return float(length) / (int(self.cells) + 2.0 * float(self.gap) * int(self.across))


def lattice_beam(beam: LatticeBeam, length: float):
    """The lattice beam of ``length`` (between its two nodes) along ``z``, its section
    centred on the axis, from ``z = gap`` on: its nodes, struts and their radii, and the
    nodes of its two end faces (lowest, highest)."""
    from morphogen.lattices.structure import lattice_structure

    a = beam.cell_size(length)
    w = int(beam.across)
    s = lattice_structure((w, w, int(beam.cells)), a, (beam.family,), beam.radius * a)
    used = np.unique(s.struts)
    keep = np.zeros(len(s.nodes), dtype=bool)
    keep[used] = True
    index = np.cumsum(keep) - 1
    nodes = s.nodes[keep] - np.array([0.5 * w * a, 0.5 * w * a, -beam.gap * w * a])
    struts = index[s.struts]
    start, end = end_faces(nodes, np.arange(len(nodes)), "z")
    return nodes, struts, np.asarray(s.radii, dtype=float), start, end


def _rotations(vectors: np.ndarray) -> np.ndarray:
    """A rotation per vector (k x 3 x 3) taking ``z`` to its direction (columns: two
    normals and the unit vector)."""
    d = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    ref = np.eye(3)[np.argmin(np.abs(d), axis=1)]
    e1 = np.cross(d, ref)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(d, e1)
    return np.stack([e1, e2, d], axis=2)


def _nest(frame: StrutFrame, beam: LatticeBeam) -> StrutFrame:
    """The frame with each of its struts replaced by a lattice beam (see the module)."""
    depth = max(len(frame.levels) - 1, 0)
    name = beam.name or f"level-{depth} struts"
    p = frame.nodes[frame.struts[:, 0]]
    q = frame.nodes[frame.struts[:, 1]]
    lengths = np.linalg.norm(q - p, axis=1)
    rot = _rotations(q - p)
    nodes = [frame.nodes]
    struts, radii, owner, links = [], [], [], list(frame.links)
    count = frame.n_nodes
    templates: dict = {}
    longest = float(lengths.max(initial=0.0))
    for s in range(frame.n_struts):
        key = round(float(lengths[s]) / longest, 9)
        if key not in templates:
            templates[key] = lattice_beam(beam, float(lengths[s]))
        local, local_struts, local_radii, start, end = templates[key]
        nodes.append(p[s] + local @ rot[s].T)
        struts.append(local_struts + count)
        radii.append(local_radii)
        owner.append(np.full(len(local_struts), s, dtype=np.int64))
        links.append((int(frame.struts[s, 0]), start + count))
        links.append((int(frame.struts[s, 1]), end + count))
        count += len(local)
    owner = np.concatenate(owner)
    levels = []
    for level in frame.levels:
        levels.append(Level(level.name, level.member[owner], level.ends))
    levels.append(Level(name, np.arange(frame.n_struts)[owner], [(a, b) for a, b in frame.struts]))
    bores = None if frame.bores is None else np.zeros(len(owner))
    meta = dict(frame.metadata)
    meta.setdefault("beams", [])
    meta["beams"] = [*meta["beams"], beam]
    return StrutFrame(
        np.vstack(nodes),
        np.vstack(struts),
        np.concatenate(radii),
        frame.young[owner],
        frame.poisson[owner],
        frame.density[owner],
        bores,
        links,
        levels,
        frame.cell,
        frame.base,
        meta,
    )


def nested_lattice(structure, beams, material=None, *, units=None, axis=None) -> StrutFrame:
    """A hierarchical lattice: each strut of ``structure`` (a lattice structure, or a
    :class:`~morphogen.lattices.buckling.StrutFrame`, with the plates of
    :func:`~morphogen.lattices.buckling.with_plates` or not) replaced by the lattice beam
    of the first of ``beams`` (:class:`LatticeBeam`), the struts of these by that of the
    second, and so on; the struts of each beam of the material of the strut it replaces
    (``material``: one for all the struts of a lattice structure, or a list by index)."""
    frame = as_frame(structure, material, units=units, axis=axis)
    if not frame.levels:
        used = np.unique(frame.struts)
        start, end = end_faces(frame.nodes, used, axis or longest_axis(frame.nodes[used]))
        frame.levels = [Level.whole(frame.n_struts, start, end)]
    beams = [beams] if isinstance(beams, LatticeBeam) else list(beams)
    if not beams:
        raise ValueError("beams: at least one LatticeBeam")
    for beam in beams:
        frame = _nest(frame, beam)
    return frame


# -- fractal frames -----------------------------------------------------------------------------


def _fractal(p, q, generation: int, cells, path: dict, out: dict) -> None:
    """Append the tubes of a frame of ``generation`` from ``p`` to ``q`` to ``out`` (as
    :func:`morphogen.models.hierarchical.frame`, in its order), with the frame of each
    generation that holds them (``path``) and the ends of the frames of each generation."""
    from morphogen.models.hierarchical import _H, _basis

    if generation == 0:
        out["tubes"].append((p, q))
        out["owners"].append(0)
        out["paths"].append(dict(path))
        return
    n = int(cells[0])
    axis = q - p
    length = float(np.linalg.norm(axis))
    e3 = axis / length
    e1, e2 = _basis(e3)
    edge = length / (_H * (n + 2))
    radius = edge / math.sqrt(3.0)
    layers = []
    for k in range(n + 1):
        centre = p + _H * edge * (k + 1) * e3
        angles = (k % 2) * math.pi / 3.0 + 2.0 * math.pi * np.arange(3) / 3.0
        ring = np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2
        layers.append(centre + radius * ring)
    for layer in layers:
        for j in range(3):
            out["tubes"].append((layer[j], layer[(j + 1) % 3]))
            out["owners"].append(generation)
            out["paths"].append(dict(path))
    compressed = [(p, v) for v in layers[0]] + [(v, q) for v in layers[-1]]
    for below, above in itertools.pairwise(layers):
        for v in below:
            near = np.argsort(np.linalg.norm(above - v, axis=1))[:2]
            compressed += [(v, above[i]) for i in near]
    for a, b in compressed:
        sub = dict(path)
        if generation - 1 >= 1:
            frames = out["frames"].setdefault(generation - 1, [])
            sub[generation - 1] = len(frames)
            frames.append((a, b))
        _fractal(a, b, generation - 1, cells[1:], sub, out)


def fractal_column(
    generation: int,
    cells=4,
    radius=0.01,
    *,
    length: float = 1.0,
    wall: float | None = None,
    material=None,
    units=None,
) -> StrutFrame:
    """A fractal frame of ``generation`` G (≥ 1) from the origin to ``(0, 0, length)``,
    as those of :class:`~morphogen.models.hierarchical.HierarchicalLattice`: ``cells``
    octahedra per frame (one number, or one per generation from the outermost), tubes of
    ``radius`` (one value, or one per generation of the frames that hold them, from G down
    to 0), hollow with ``wall`` (None: solid), of ``material``. Its levels: the column, the
    frames of generations G − 1 down to 1 (``generation-g frames``) and the tubes."""
    g = int(generation)
    if not 1 <= g <= 3:
        raise ValueError("generation: from 1 to 3")
    counts = (int(cells),) * g if np.ndim(cells) == 0 else tuple(int(c) for c in cells)
    if len(counts) != g or any(c < 1 for c in counts):
        raise ValueError("cells: a positive number, or one per generation")
    radii = (float(radius),) * (g + 1) if np.ndim(radius) == 0 else tuple(float(r) for r in radius)
    if len(radii) != g + 1 or any(not r > 0 for r in radii):
        raise ValueError("radius: a positive radius, or one per generation (G down to 0)")
    out = {"tubes": [], "owners": [], "paths": [], "frames": {}}
    p, q = np.zeros(3), np.array([0.0, 0.0, float(length)])
    _fractal(p, q, g, counts, {}, out)
    from morphogen.lattices.structure import merge_points

    ends = np.array(out["tubes"], dtype=float)  # (m, 2, 3)
    m = len(ends)
    shortest = float(np.min(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)))
    nodes, index = merge_points(ends.reshape(-1, 3), 1e-6 * shortest)
    struts = index.reshape(m, 2)

    def node_of(point):
        return int(np.argmin(np.linalg.norm(nodes - point, axis=1)))

    owners = np.asarray(out["owners"], dtype=np.int64)
    tube_radii = np.asarray(radii, dtype=float)[g - owners]
    bores = None
    if wall is not None:
        if not 0.0 < float(wall) < float(tube_radii.min()):
            raise ValueError("wall: a thickness in (0, the least radius)")
        bores = tube_radii - float(wall)
    young, poisson, density = strut_materials(np.zeros(m, dtype=np.int64), (), material, units)
    levels = [Level.whole(m, [node_of(p)], [node_of(q)], "column")]
    for gen in range(g - 1, 0, -1):
        frames = out["frames"].get(gen, [])
        member = np.array([path.get(gen, -1) for path in out["paths"]], dtype=np.int64)
        levels.append(
            Level(f"generation-{gen} frames", member, [(node_of(a), node_of(b)) for a, b in frames])
        )
    from morphogen.models.hierarchical import _H

    edge = float(length) / (_H * (counts[0] + 2))
    return StrutFrame(
        nodes,
        struts,
        tube_radii,
        young,
        poisson,
        density,
        bores,
        levels=levels,
        cell=_H * edge,
        metadata={
            "axis": "z",
            "source": "fractal frame",
            "generation": g,
            "cells": counts,
            "owners": owners,
        },
    )
