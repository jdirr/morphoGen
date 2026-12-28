"""The struts of an open foam or of a printed lattice, from its image: the nodes, the struts that
join them and the section of each (theory.md §409).

**The skeleton.** The phase is thinned to a skeleton one voxel wide (Lee, Kashyap & Chu 1994, from
scikit-image). Its voxels are joined to their 26 neighbours: those with three neighbours or more,
grouped where they touch, are the nodes; the chains of voxels between them are the struts, and the
voxels with one neighbour are free ends.

**The sections.** Each voxel of the phase belongs to the nearest voxel of the skeleton. The section
of a strut is the volume of the voxels that belong to its chain over the length of the chain, and
its radius that of the disc of this section. The volume near a node belongs to the node and
thickens no strut. With ``content``, the share of each voxel that is solid, the volumes are the
sums of these shares: struts a few voxels wide are measured on the gray levels of a tomogram, whose
sum depends on no threshold, where a thresholded image may double their section.

**The clean-up.** The thinning leaves short spurs, and splits a node where more than three struts
meet into several close ones. In turn, until nothing changes: the struts with a free end are
removed (unless this end is on a face of the image that ``keep`` names, or they are longer than
``spur``), the struts shorter than ``merge`` are shrunk to a node, and the nodes left with two
struts are dissolved into one strut that passes through them.

Lee, T.-C., Kashyap, R. L., Chu, C.-N. (1994). Building skeleton models via 3-D medial surface/axis
thinning algorithms. *CVGIP: Graph. Models Image Process.* 56(6), 462-478.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from morphogen.analysis.basic import indicator

#: The voxels by which the phase is continued beyond the faces kept
PAD = 24


@dataclass
class StrutNetwork:
    """The struts found in an image: the ``nodes`` (n x 3, in the units of the spacing, the centre
    of the first voxel at half a spacing), the ``struts`` (pairs of nodes, m x 2) with their
    ``radii`` (of the disc of their mean section) and their ``lengths`` along the skeleton, the
    ``paths`` of the skeleton (one array of points per strut, its nodes at its ends) with the
    ``volumes`` of their points, the ``node_volumes``, and ``info`` (what the clean-up removed)."""

    nodes: np.ndarray
    struts: np.ndarray
    radii: np.ndarray
    lengths: np.ndarray
    paths: list
    volumes: list
    node_volumes: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_struts(self) -> int:
        return len(self.struts)

    def coordination(self) -> np.ndarray:
        """The number of struts that meet at each node."""
        return np.bincount(self.struts.ravel(), minlength=self.n_nodes)

    def pieces(self, number: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The struts cut into ``number`` pieces of equal length along their paths, between their
        two ends in the volumes of their nodes: the points (the nodes of the network first), the
        pieces (pairs of points), the radius of each and the strut that it belongs to. A curved
        strut keeps its course and a tapered one its sections; a strut with fewer points than
        pieces is cut into fewer. The volume of a node is shared between the ends that enter it,
        by their lengths: they have one radius."""
        n = int(number)
        if n < 1:
            raise ValueError(f"pieces: at least 1, got {number!r}")
        points, pairs, radii, owner = [self.nodes], [], [], []
        count = self.n_nodes
        reach = np.zeros(self.n_nodes)  # the length of the ends in each node
        ends = []
        for k, (path, volume) in enumerate(zip(self.paths, self.volumes, strict=True)):
            path = _smooth(path)
            s = _abscissa(path)
            lo, hi, share = _chain(s)
            m = max(1, min(n, len(path) - 2))
            cuts = np.linspace(lo, hi, m + 1)
            v, length = volume[1:-1], share[1:-1]
            if len(v):
                piece = np.clip(np.searchsorted(cuts, s[1:-1], side="right") - 1, 0, m - 1)
                v = np.bincount(piece, v, minlength=m)
                length = np.bincount(piece, length, minlength=m)
                area = np.divide(v, length, out=np.zeros(m), where=length > 0)
            else:
                area = np.zeros(m)
            chain = [self.struts[k, 0]]
            whole = list(np.where(area > 0, np.sqrt(area / np.pi), self.radii[k]))
            if lo > 0:
                ends.append((len(radii), self.struts[k, 0]))
                reach[self.struts[k, 0]] += lo
                whole = [np.nan, *whole]
            else:
                cuts = cuts[1:]
            if hi < s[-1]:
                ends.append((len(radii) + len(whole), self.struts[k, 1]))
                reach[self.struts[k, 1]] += s[-1] - hi
                whole = [*whole, np.nan]
            else:
                cuts = cuts[:-1]
            points.append(np.stack([np.interp(cuts, s, path[:, a]) for a in range(3)], axis=1))
            chain += [*range(count, count + len(cuts)), self.struts[k, 1]]
            count += len(cuts)
            pairs += list(pairwise(chain))
            radii += whole
            owner += [k] * len(whole)
        radii, owner = np.asarray(radii, dtype=float), np.asarray(owner, dtype=np.int64)
        for piece, node in ends:
            radii[piece] = np.sqrt(self.node_volumes[node] / (np.pi * reach[node]))
        thin = ~(radii > 0)
        radii[thin] = self.radii[owner[thin]]
        return (np.concatenate(points), np.asarray(pairs, dtype=np.int64).reshape(-1, 2), radii,
                owner)  # fmt: skip

    def frame(self, young: float, poisson: float = 0.3, density: float = 1.0, *, pieces: int = 1):
        """The :class:`~morphogen.lattices.buckling.StrutFrame` of the network: each strut in
        ``pieces`` (:meth:`pieces`), all of one material."""
        from morphogen.lattices.buckling import StrutFrame

        nodes, struts, radii, owner = self.pieces(pieces)
        return StrutFrame(nodes, struts, radii, young, poisson, density,
                          metadata={"strut": owner})  # fmt: skip


def _smooth(path: np.ndarray, times: int = 2) -> np.ndarray:
    """A path of voxels with the staircase of its steps smoothed out, its ends held."""
    path = np.array(path, dtype=float)
    for _ in range(times if len(path) > 2 else 0):
        path[1:-1] = 0.25 * path[:-2] + 0.5 * path[1:-1] + 0.25 * path[2:]
    return path


def _abscissa(path: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def _chain(s: np.ndarray) -> tuple[float, float, np.ndarray]:
    """The stretch of a path between its nodes, and the length that each of its points stands for:
    its first and last points reach half a step beyond them, the rest is in the nodes."""
    if len(s) < 3:
        return 0.0, float(s[-1]), np.zeros(len(s))
    step = np.diff(s)
    usual = float(np.median(step[1:-1])) if len(step) > 2 else np.inf
    first, last = min(step[0], usual) / 2, min(step[-1], usual) / 2
    half = np.r_[0.0, first, 0.5 * step[1:-1], last]  # before each point, and after the last
    share = np.zeros(len(s))
    share[1:-1] = half[1:-1] + half[2:]
    return float(s[1] - first), float(s[-2] + last), share


def strut_network(image, phase: int = 1, *, content=None, reach: int = 0,
                  merge: float | None = None, spur: float | None = None, keep=(),
                  spacing=None) -> StrutNetwork:  # fmt: skip
    """The struts of ``phase`` in an image (see the module). ``content``: the solid share of each
    voxel (None: 1 on the phase), counted on the phase and on the voxels up to ``reach`` steps
    around it, where the blur of a tomogram spreads a part of the solid. ``merge``: the length under
    which a strut is shrunk to a node (None: twice the mean radius of the struts; 0: none).
    ``spur``: the length under which a strut with a free end is removed (None: any). ``keep``: the
    faces on which free ends are kept, among ``"x-"``, ``"x+"``, ... ``"z+"``: a strut cut by
    another face is removed, and a part of its volume may go to the struts beside it. Needs
    scikit-image (``pip install 'morphogen[surface]'``).

    The thinning needs the whole phase in memory (a byte per voxel) and takes about 15 s for 330
    million voxels of a foam that fills 5 % of them."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    try:
        from skimage.morphology import skeletonize
    except ImportError:  # depends on the environment
        raise ImportError(
            "strut_network needs the optional 'scikit-image' package (the 'surface' extra): "
            "pip install 'morphogen[surface]'"
        ) from None

    solid = np.asarray(indicator(image, phase)).astype(bool)
    if solid.ndim != 3:
        raise ValueError("strut_network: a 3D image")
    names = [f"{axis}{side}" for axis in "xyz" for side in "-+"]
    if any(face not in names for face in keep):
        raise ValueError(f"keep: faces among {', '.join(names)}")
    h = np.broadcast_to(np.asarray(getattr(image, "spacing", 1.0) if spacing is None else spacing,
                                   dtype=float), (3,))  # fmt: skip
    # the kept faces: the phase goes on beyond them to a plate that joins its struts, so that the
    # thinning, which may delete a branch with a free end, brings its skeleton to them
    beyond = [tuple(PAD * (f"{axis}{side}" in keep) for side in "-+") for axis in "xyz"]
    padded = np.pad(solid, beyond, mode="edge") if keep else solid
    for name in keep:
        plate = slice(0, 3) if name[1] == "-" else slice(-3, None)
        padded[(slice(None),) * "xyz".index(name[0]) + (plate,)] = True
    points = np.argwhere(skeletonize(padded) > 0) - [b[0] for b in beyond]
    del padded
    points = points[((points >= 0) & (points < solid.shape)).all(axis=1)]
    if len(points) < 2:
        raise ValueError("strut_network: the phase has no strut")
    # the volume that belongs to each voxel of the skeleton
    counted = solid
    if reach > 0 and content is not None:
        counted = ndimage.binary_dilation(solid, iterations=int(reach))
    voxels = np.argwhere(counted)
    owner = cKDTree(points * h).query(voxels * h, workers=-1)[1]
    weight = None if content is None else np.asarray(content)[tuple(voxels.T)].astype(float)
    volume = np.bincount(owner, weight, minlength=len(points)) * float(np.prod(h))
    del voxels, owner, weight, counted
    graph = _trace(points, h, np.maximum(volume, 0.0))
    face = np.zeros(len(graph.nodes), dtype=bool)
    ends = np.asarray(graph.nodes)
    for name in keep:
        axis = "xyz".index(name[0])
        edge = 0.5 * h[axis] if name[1] == "-" else (solid.shape[axis] - 0.5) * h[axis]
        face |= np.abs(ends[:, axis] - edge) < 1.5 * h[axis]
    if merge is None:
        held = sum(float(v.sum()) for v in graph.volumes)
        length = sum(float(_abscissa(p)[-1]) for p in graph.paths)
        merge = 2.0 * np.sqrt(held / (np.pi * length))
    info = _clean(graph, float(merge), np.inf if spur is None else float(spur), face)
    return _network(graph, info)


@dataclass
class _Graph:
    """The struts while they are cleaned up: the positions and volumes of the nodes, the pairs of
    nodes of the struts (None once removed), their paths and the volumes of their points."""

    nodes: list
    node_volumes: list
    ends: list
    paths: list
    volumes: list


def _trace(points: np.ndarray, h: np.ndarray, volume: np.ndarray) -> _Graph:
    """The nodes and the chains of the voxels of a skeleton."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(points)
    size = points.max(axis=0) + 3
    code = (points[:, 0] * size[1] + points[:, 1]) * size[2] + points[:, 2]
    order = np.argsort(code)
    ranked = code[order]
    pairs = []
    for step in np.ndindex(3, 3, 3):
        d = np.array(step) - 1
        shift = (d[0] * size[1] + d[1]) * size[2] + d[2]
        if shift <= 0:
            continue
        rank = np.minimum(np.searchsorted(ranked, code + shift), n - 1)
        # two codes may differ by the shift across the edge of the box: compare the points
        other = order[rank]
        near = np.flatnonzero((points[other] == points + d).all(axis=1))
        pairs.append(np.stack([near, other[near]], axis=1))
    pairs = np.concatenate(pairs)
    degree = np.bincount(pairs.ravel(), minlength=n)
    junction = degree >= 3
    # the nodes: the junctions that touch, and the free ends
    inside = pairs[junction[pairs].all(axis=1)]
    _, label = connected_components(
        coo_matrix((np.ones(len(inside)), (inside[:, 0], inside[:, 1])), shape=(n, n)),
        directed=False,
    )
    seeds = np.unique(label[junction])
    node = np.full(n, -1)
    node[junction] = np.searchsorted(seeds, label[junction])
    count = len(seeds)
    free = np.flatnonzero(degree <= 1)
    node[free] = count + np.arange(len(free))
    count += len(free)
    held = node >= 0
    size_of = np.bincount(node[held], minlength=count)
    centres = np.stack([np.bincount(node[held], (points[held, a] + 0.5) * h[a], minlength=count)
                        for a in range(3)], axis=1) / size_of[:, None]  # fmt: skip
    mass = np.bincount(node[held], volume[held], minlength=count)
    graph = _Graph(list(centres), list(mass), [], [], [])

    neighbours = [[] for _ in range(n)]
    for a, b in pairs.tolist():
        neighbours[a].append(b)
        neighbours[b].append(a)
    node = node.tolist()
    seen = np.zeros(n, dtype=bool)
    where = (points + 0.5) * h
    for start in np.flatnonzero(held).tolist():
        for first in neighbours[start]:
            if node[first] >= 0:
                # two free ends side by side, or a free end that touches a junction
                if node[first] != node[start] and start < first:
                    graph.ends.append((node[start], node[first]))
                    graph.paths.append(np.stack([centres[node[start]], centres[node[first]]]))
                    graph.volumes.append(np.zeros(2))
                continue
            if seen[first]:
                continue
            chain, before, here = [], start, first
            while node[here] < 0:
                seen[here] = True
                chain.append(here)
                after = [k for k in neighbours[here] if k != before]
                before, here = here, after[0]
            graph.ends.append((node[start], node[here]))
            graph.paths.append(
                np.concatenate([[centres[node[start]]], where[chain], [centres[node[here]]]])
            )
            graph.volumes.append(np.r_[0.0, volume[chain], 0.0])
    return graph


def _clean(graph: _Graph, merge: float, spur: float, face: np.ndarray) -> dict:
    """The clean-up of the module, in place: what it removed."""
    info = {"spurs": 0, "spur_volume": 0.0, "merged": 0, "dissolved": 0, "loops": 0,
            "merge": merge}  # fmt: skip
    face = face.tolist()
    at = [set() for _ in graph.nodes]  # the struts at each node
    for k, (a, b) in enumerate(graph.ends):
        at[a].add(k)
        at[b].add(k)
    lengths = [float(_abscissa(_smooth(p))[-1]) for p in graph.paths]

    def remove(k: int) -> None:
        for node in graph.ends[k]:
            at[node].discard(k)
        graph.ends[k] = None

    changed = True
    while changed:
        changed = False
        for k, ends in enumerate(graph.ends):  # the spurs and the loops
            if ends is None:
                continue
            a, b = ends
            loose = [v for v in ends if len(at[v]) == 1 and not face[v]]
            if a == b or (loose and lengths[k] < spur):
                info["loops" if a == b else "spurs"] += 1
                info["spur_volume"] += float(graph.volumes[k].sum())
                remove(k)
                changed = True
        for k, ends in enumerate(graph.ends):  # the short struts
            if ends is None or ends[0] == ends[1] or lengths[k] >= merge:
                continue
            a, b = ends
            remove(k)
            wa, wb = max(len(at[a]), 1), max(len(at[b]), 1)
            graph.nodes[a] = (wa * graph.nodes[a] + wb * graph.nodes[b]) / (wa + wb)
            graph.node_volumes[a] += graph.node_volumes[b] + float(graph.volumes[k].sum())
            face[a] = face[a] or face[b]
            for other in list(at[b]):
                graph.ends[other] = tuple(a if v == b else v for v in graph.ends[other])
                at[a].add(other)
            at[b] = set()
            for other in at[a]:  # its struts start from its new place
                for end, v in enumerate(graph.ends[other]):
                    if v == a:
                        graph.paths[other][-end] = graph.nodes[a]
                lengths[other] = float(_abscissa(_smooth(graph.paths[other]))[-1])
            info["merged"] += 1
            changed = True
        for v, struts in enumerate(at):  # the nodes with two struts
            if len(struts) != 2 or face[v]:
                continue
            k, other = struts
            if v == graph.ends[k][0] == graph.ends[k][1] or graph.ends[k] is None:
                continue
            one = graph.paths[k], graph.volumes[k]
            two = graph.paths[other], graph.volumes[other]
            if graph.ends[k][1] != v:
                one = one[0][::-1], one[1][::-1]
            if graph.ends[other][0] != v:
                two = two[0][::-1], two[1][::-1]
            a = graph.ends[k][0] if graph.ends[k][1] == v else graph.ends[k][1]
            b = graph.ends[other][1] if graph.ends[other][0] == v else graph.ends[other][0]
            graph.paths[k] = np.concatenate([one[0], two[0][1:]])
            graph.volumes[k] = np.r_[one[1][:-1], graph.node_volumes[v], two[1][1:]]
            remove(other)
            at[v].discard(k)
            graph.ends[k] = (a, b)
            at[a].add(k)
            at[b].add(k)
            lengths[k] = float(_abscissa(_smooth(graph.paths[k]))[-1])
            info["dissolved"] += 1
            changed = True
    return info


def _network(graph: _Graph, info: dict) -> StrutNetwork:
    """The struts left, their nodes numbered again."""
    kept = [k for k, ends in enumerate(graph.ends) if ends is not None]
    if not kept:
        raise ValueError("strut_network: no strut left after the clean-up")
    struts = np.asarray([graph.ends[k] for k in kept], dtype=np.int64)
    used, struts = np.unique(struts, return_inverse=True)
    paths = [graph.paths[k] for k in kept]
    volumes = [graph.volumes[k] for k in kept]
    lengths, radii = np.zeros(len(kept)), np.zeros(len(kept))
    for k, (path, volume) in enumerate(zip(paths, volumes, strict=True)):
        s = _abscissa(_smooth(path))
        lengths[k] = s[-1]
        share = _chain(s)[2].sum()
        if share > 0:
            radii[k] = np.sqrt(volume.sum() / (np.pi * share))
    bare = radii <= 0  # struts without a voxel of their own: the median of the others
    radii[bare] = np.median(radii[~bare]) if (~bare).any() else np.nan
    info["bare"] = int(bare.sum())
    return StrutNetwork(np.asarray([graph.nodes[v] for v in used]), struts.reshape(-1, 2), radii,
                        lengths, paths, volumes, np.asarray([graph.node_volumes[v] for v in used]),
                        info)  # fmt: skip


__all__ = ["StrutNetwork", "strut_network"]
