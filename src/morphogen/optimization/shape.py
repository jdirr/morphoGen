"""Shape sensitivities on conforming meshes: the derivatives of homogenized tensors with
respect to the parameters of an implicit geometry, through the velocity of the nodes of
its mesh.

A parameter ``θ`` of a microstructure moves the surfaces of its phases: where a smooth
leaf ``f(x, θ)`` of its function (:mod:`morphogen.models.trees`; the function of the phase
for the structures of one leaf) bounds the phase, its zero moves along its normal ``n =
∇f / |∇f|`` at the speed ``V = -(∂f/∂θ) / |∇f|``. Each face ``k`` of the interfaces of a
conforming mesh gives a condition on the velocity ``v`` of its nodes, ``n_k · v = V_k``, at
its centre; a node takes the least-squares velocity of least norm over the faces about it,
the directions that its faces hardly see left out (Aebersold, Bräunlich and Fuge 2026,
their §5.1: the derivative of the vertex of dual contouring): on a smooth surface the
normal velocity, on a sharp edge the velocity that follows both faces, at a corner the
three (:func:`shape_velocity`). The
mid-edge nodes of 10-node elements follow the faces of their edges. ``∂f/∂θ`` comes from
the leaves themselves: a uniform offset of the phase (``-1`` for the distances of its
leaves), a parameter of chosen leaves (the thickness of the shell of a part, of a skin),
or finite differences of the structures regenerated at ``θ ± δ`` (:func:`parameter_speed`).

The homogenized tensor of a periodic cell, ``C_ij = (1/V) a(u_i, u_j)`` with ``u_i`` the
displacements of the unit strains (the temperatures of the unit gradients) and ``a`` the
energy of the elements, is stationary in the fluctuations: their change drops out of its
derivative, and so does that of the affine part where the nodes of the faces of the box
move as their periodic images do. Its derivative under the motion ``x + θ v`` of the nodes
is then that of the energy of the elements alone, the fields held:

    dC_ij / dθ = (1/V) u_i · (dK/dθ) u_j,

computed by centred differences of the assembled matrix of the moved mesh (the elements of
:mod:`morphogen.homogenization.fe`, 4-node, 10-node curved, ``bbar``): the exact derivative
of the discrete tensor for that motion of the nodes, to the round-off of the differences
(:func:`tensor_sensitivity`). Kinematic conditions (``kubc``) hold the nodes of the faces of
the box; periodic ones let them slide along the faces with their images. Only the nodes of
the interfaces move: the elements about them carry the change, which converges to the
shape derivative of the continuous problem as the mesh is refined.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from morphogen.mesh.tetra import TET_EDGES, TET_FACES, TetMesh, tet_volumes

#: The share of the largest eigenvalue of the normals about a node below which a direction
#: is left out of its least-squares velocity (the role of Aebersold et al.'s
#: MIN_NORM_WEIGHT, without its shrinking of the normal speed): no sliding along a smooth
#: surface, none along a sharp edge
WEIGHT = 1e-3


def interface_faces(mesh: TetMesh) -> tuple[np.ndarray, np.ndarray, tuple]:
    """The faces of the interfaces of a mesh (corner nodes), the leaf that each lies on,
    and the names of the leaves: those of a mesh of a tree
    (:meth:`~morphogen.mesh.tetra.TetMesh.named_faces`), or else the faces between two
    phases and the free faces off the box (a porous mesh: the walls of its pores), all on
    one leaf, the function of the phase (named ``""``)."""
    if mesh.faces is not None and mesh.leaf_names is not None:
        return mesh.faces, mesh.face_leaves, mesh.leaf_names
    corners = mesh.elements[:, :4]
    faces = corners[:, TET_FACES].reshape(-1, 3)
    owner = np.repeat(np.arange(len(corners)), 4)
    key = np.sort(faces, axis=1)
    _, first, inverse, counts = np.unique(
        key, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    inverse = inverse.ravel()
    # faces of two elements of different phases, once
    phases = np.full((len(first), 2), -1, dtype=np.int64)
    order = np.argsort(inverse, kind="stable")
    sorted_inverse = inverse[order]
    starts = np.searchsorted(sorted_inverse, np.arange(len(first)))
    phases[:, 0] = mesh.phase[owner[order[starts]]]
    two = counts == 2
    phases[two, 1] = mesh.phase[owner[order[starts[two] + 1]]]
    between = two & (phases[:, 0] != phases[:, 1])
    tol = mesh.tolerance()
    single = counts == 1
    centre = mesh.nodes[faces[first]].mean(axis=1)
    on_box = np.any((np.abs(centre - mesh.lower) <= tol) | (np.abs(centre - mesh.upper) <= tol), 1)
    chosen = between | (single & ~on_box)
    out = faces[first[chosen]]
    return out, np.zeros(len(out), dtype=np.int64), ("",)


def _leaf_functions(mesh: TetMesh, micro, names) -> list[Callable]:
    """The functions of the leaves that the faces of a mesh lie on: those of the tree of
    ``micro`` whose names the mesh lists, or the function of its phase 1."""
    if names == ("",):

        def phase(points):
            return np.asarray(micro.level_set_at(points, np.inf), dtype=float)

        return [phase]
    depth = float(mesh.metadata.get("sharp_edges", {}).get("depth", 0.0))
    tree = getattr(micro, "implicit_tree", lambda depth: None)(depth)
    if tree is None or tuple(tree.names) != tuple(names):
        raise ValueError(
            "shape_velocity: the leaves of the mesh are not those of this structure "
            f"(mesh {list(names)}, structure {None if tree is None else tree.names})"
        )
    band = float(np.max(mesh.size))
    return [lambda points, leaf=leaf: leaf.at(points, band) for leaf in tree.leaves]


def _speeds(speed, names) -> Callable:
    """``∂f/∂θ`` of each leaf at points: a number for all, a mapping by leaf name (the
    others 0), or a function ``(points, leaf) -> values``."""
    if callable(speed):
        return speed
    if isinstance(speed, dict):
        unknown = sorted(set(speed) - set(names))
        if unknown:
            raise ValueError(f"speed: {unknown} are not leaves of the mesh ({list(names)})")

        def by_leaf(points, leaf):
            value = speed.get(names[leaf], 0.0)
            if callable(value):
                return np.asarray(value(points), dtype=float)
            return np.full(len(points), float(value))

        return by_leaf
    value = float(speed)
    return lambda points, leaf: np.full(len(points), value)


def shape_velocity(mesh: TetMesh, micro, speed=-1.0, *, weight: float = WEIGHT) -> np.ndarray:
    """The velocity of the nodes of a conforming mesh of ``micro`` (rows: its nodes, corners
    and mid-edge nodes) under a parameter ``θ`` whose derivative of the leaves is ``speed``
    (see the module): ``-1`` (default) moves every face of the phase 1 outward at unit speed
    (a uniform thickening, for leaves that are distances); a mapping ``{leaf name: ∂f/∂θ}``
    (a number or a function of points) moves those leaves only (``{"shell": -1}``: the
    thickness of the shell of a part); a function ``(points, leaf) -> ∂f/∂θ`` any parameter
    (:func:`parameter_speed`). The nodes off the interfaces stay. ``mesh``: the mesh of the
    problem whose tensor is differentiated (``problem.mesh``, its voids removed)."""
    faces, leaves, names = interface_faces(mesh)
    velocity = np.zeros((mesh.n_nodes, 3))
    if not len(faces):
        return velocity
    functions = _leaf_functions(mesh, micro, names)
    speeds = _speeds(speed, names)
    p = mesh.nodes[faces]
    centres = p.mean(axis=1)
    edge = float(np.mean(np.linalg.norm(p[:, 1] - p[:, 0], axis=1)))
    step = 1e-4 * max(edge, 1e-30)
    normals = np.zeros((len(faces), 3))
    rates = np.zeros(len(faces))
    for k in np.unique(leaves):
        rows = np.flatnonzero(leaves == k)
        c = centres[rows]
        grad = np.empty((len(rows), 3))
        for d in range(3):
            e = np.zeros(3)
            e[d] = step
            grad[:, d] = (functions[k](c + e) - functions[k](c - e)) / (2.0 * step)
        norm = np.linalg.norm(grad, axis=1)
        ok = norm > 0
        normals[rows[ok]] = grad[ok] / norm[ok, None]
        derivative = np.asarray(speeds(c, int(k)), dtype=float).reshape(-1)
        rates[rows[ok]] = -derivative[ok] / norm[ok]
    # the least-squares velocity of each node over its faces: sum n n^T v = sum V n
    targets = [faces]
    if mesh.order == 2:  # the mid-edge nodes of the edges of the faces
        targets.append(_face_midpoints(mesh, faces))
    gram = np.zeros((mesh.n_nodes, 3, 3))
    rhs = np.zeros((mesh.n_nodes, 3))
    for nodes in targets:
        for j in range(3):
            np.add.at(gram, nodes[:, j], normals[:, :, None] * normals[:, None, :])
            np.add.at(rhs, nodes[:, j], rates[:, None] * normals)
    touched = np.flatnonzero(gram[:, 0, 0] + gram[:, 1, 1] + gram[:, 2, 2] > 0)
    # the least-norm solution: the directions that the faces hardly see (below ``weight``
    # of the largest) left out, so that a node of a smooth surface does not slide along it
    values, vectors = np.linalg.eigh(gram[touched])
    seen = values > weight * values[:, -1:]
    along = np.einsum("nji,nj->ni", vectors, rhs[touched])
    with np.errstate(divide="ignore", invalid="ignore"):
        along = np.where(seen, along / values, 0.0)
    velocity[touched] = np.einsum("nji,ni->nj", vectors, along)
    return velocity


def _face_midpoints(mesh: TetMesh, faces: np.ndarray) -> np.ndarray:
    """The mid-edge nodes of the three edges of each face of a 10-node mesh (columns: the
    edges (0, 1), (1, 2), (2, 0) of the face)."""
    pairs = np.sort(mesh.elements[:, TET_EDGES], axis=2).reshape(-1, 2)
    middles = mesh.elements[:, 4:].reshape(-1)
    size = int(mesh.n_nodes)
    keys = pairs[:, 0] * size + pairs[:, 1]
    keys, first = np.unique(keys, return_index=True)
    middles = middles[first]
    out = np.empty_like(faces)
    for j, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        lo = np.minimum(faces[:, a], faces[:, b])
        hi = np.maximum(faces[:, a], faces[:, b])
        out[:, j] = middles[np.searchsorted(keys, lo * size + hi)]
    return out


def held_velocity(mesh: TetMesh, velocity: np.ndarray, bc: str) -> np.ndarray:
    """The velocity that the boundary conditions allow: kinematic ones (``kubc``) hold the
    nodes of the faces of the box, periodic ones let them slide along their faces, each
    moving as its images (their mean)."""
    v = np.array(velocity, dtype=float)
    tol = mesh.tolerance()
    on = np.zeros((mesh.n_nodes, 3), dtype=bool)
    for d in range(3):
        on[:, d] = (np.abs(mesh.nodes[:, d] - mesh.lower[d]) <= tol) | (
            np.abs(mesh.nodes[:, d] - mesh.upper[d]) <= tol
        )
    if bc == "kubc":
        v[on.any(axis=1)] = 0.0
        return v
    if bc != "periodic":
        raise ValueError("shape sensitivities: periodic or kinematic (kubc) conditions")
    v[on] = 0.0  # no motion across a face
    for _ in range(3):  # the images of a node on an edge or a corner: in turn
        for d in range(3):
            pairs = mesh.periodic_pairs(d)
            if len(pairs):
                mean = 0.5 * (v[pairs[:, 0]] + v[pairs[:, 1]])
                v[pairs[:, 0]] = mean
                v[pairs[:, 1]] = mean
    return v


def _moved(mesh: TetMesh, nodes: np.ndarray) -> TetMesh:
    return TetMesh(nodes, mesh.elements, mesh.phase, mesh.lower, mesh.upper, mesh.periodic)


def tensor_sensitivity(problem, velocity: np.ndarray, *, relative_step: float = 1e-6):
    """The homogenized tensor of a finite element problem
    (:class:`~morphogen.homogenization.fe.FEElasticProblem`: the 6 x 6 stiffness, Voigt
    order; :class:`~morphogen.homogenization.fe.FEThermalProblem`: the 3 x 3 conductivity)
    and its derivative under the motion ``x + θ v`` of the nodes of its mesh (``velocity``:
    a row per node of ``problem.mesh``, held by :func:`held_velocity`), the fields of the
    unit loadings held (see the module). ``relative_step``: that of the centred
    differences of the assembled matrix, as a share of the mean length of the edges over
    the largest velocity."""
    from morphogen.homogenization.core import Loading
    from morphogen.homogenization.elements import tensor_to_voigt
    from morphogen.homogenization.fe import assemble

    if problem.bc not in ("periodic", "kubc"):
        raise ValueError("tensor_sensitivity: periodic or kinematic (kubc) conditions")
    mesh = problem.mesh
    nd = problem.nd
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (mesh.n_nodes, 3):
        raise ValueError(
            f"velocity: a row per node of the problem's mesh ({mesh.n_nodes}), got {velocity.shape}"
        )
    velocity = held_velocity(mesh, velocity, problem.bc)
    count = 6 if nd == 3 else 3
    fields = []
    tensor = np.zeros((count, count))
    for j in range(count):
        unit = np.zeros(count)
        unit[j] = 1.0
        if nd == 3:
            sol = problem.solve(Loading.strain(unit), fields=True)
            fields.append(np.asarray(sol.fields["displacement"], dtype=float).reshape(-1))
            tensor[:, j] = tensor_to_voigt(sol.stress, strain=False)
        else:
            sol = problem.solve(Loading.gradient(unit, physics=problem.physics), fields=True)
            fields.append(np.asarray(sol.fields["temperature"], dtype=float).reshape(-1))
            tensor[:, j] = -np.asarray(sol.stress, dtype=float).reshape(-1)
    largest = float(np.abs(velocity).max())
    if largest == 0.0:
        return 0.5 * (tensor + tensor.T), np.zeros((count, count))
    edges = (
        mesh.nodes[mesh.elements[:, TET_EDGES[:, 1]]]
        - mesh.nodes[mesh.elements[:, TET_EDGES[:, 0]]]
    )
    step = relative_step * float(np.linalg.norm(edges, axis=2).mean()) / largest
    matrices = []
    for sign in (1.0, -1.0):
        moved = _moved(mesh, mesh.nodes + sign * step * velocity)
        matrices.append(
            assemble(moved, nd, problem.mat, problem.table.matrices, problem.integration)
        )
    change = (matrices[0] - matrices[1]) / (2.0 * step)
    u = np.stack(fields, axis=1)  # (dofs, count)
    derivative = u.T @ (change @ u) / problem.box_volume
    return 0.5 * (tensor + tensor.T), 0.5 * (derivative + derivative.T)


def volume_sensitivity(mesh: TetMesh, velocity: np.ndarray, phases=None) -> float:
    """The derivative of the volume of the elements of ``phases`` (all by default) under the
    motion ``x + θ v`` of the nodes of the mesh: the integral of the normal velocity over
    their boundary (straight elements; the curved 10-node elements by their corners)."""
    keep = np.ones(mesh.n_elements, dtype=bool) if phases is None else np.isin(mesh.phase, phases)
    corners = mesh.elements[keep, :4]
    v = np.asarray(velocity, dtype=float)
    scale = float(np.max(mesh.size))
    step = 1e-7 * scale / max(float(np.abs(v).max()), 1e-300)
    up = tet_volumes(mesh.nodes + step * v, corners).sum()
    down = tet_volumes(mesh.nodes - step * v, corners).sum()
    return float((up - down) / (2.0 * step))


def parameter_speed(structure: Callable, theta: float, step: float) -> Callable:
    """``∂f/∂θ`` of the leaves of a structure by centred differences: ``structure(θ)``
    makes the realization at ``θ`` (the same leaves at ``θ ± step``, the same seed), whose
    leaves (:meth:`~morphogen.models.base.Microstructure.implicit_tree`, or its function
    of phase 1) are taken at the points. A function ``(points, leaf) -> values`` for
    :func:`shape_velocity`."""
    theta, step = float(theta), float(step)
    cache: dict = {}

    def functions(sign):
        if sign not in cache:
            micro = structure(theta + sign * step)
            tree = getattr(micro, "implicit_tree", lambda depth: None)(0.0)
            if tree is None:
                cache[sign] = [lambda points, micro=micro: micro.level_set_at(points, np.inf)]
            else:
                band = float(np.max(micro.domain.lengths))
                cache[sign] = [
                    lambda points, leaf=leaf: leaf.at(points, band) for leaf in tree.leaves
                ]
        return cache[sign]

    def speed(points, leaf):
        up, down = functions(1.0)[leaf], functions(-1.0)[leaf]
        return (np.asarray(up(points), dtype=float) - np.asarray(down(points), dtype=float)) / (
            2.0 * step
        )

    return speed


__all__ = [
    "WEIGHT",
    "held_velocity",
    "interface_faces",
    "parameter_speed",
    "shape_velocity",
    "tensor_sensitivity",
    "volume_sensitivity",
]
