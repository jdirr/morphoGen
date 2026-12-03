"""Tetrahedral meshes of a ball, symmetric with respect to its centre.

The spherical volume elements of Glüge, Weber and Bertram (2012) couple each point of
their surface to its antipode, the only point of the sphere whose normal is opposite
(antipodal boundary conditions, :func:`morphogen.homogenization.fe.antipodal_map`). A
mesh of the ball whose nodes and faces are symmetric with respect to its centre makes
these conditions exact: every node of the sphere has a node at its antipode.

The ball is the image of the cube ``[-1, 1]^3`` meshed by its Kuhn triangulation (six
tetrahedra per cube of a regular grid, reflected along the odd cubes,
:func:`~morphogen.mesh.conforming.background_mesh`) by the radial map
``x -> x |x|_inf / |x|_2``, which sends each cube centred at the origin onto the sphere
of the same radius. The triangulation is symmetric with respect to the centre for any
number of divisions (the reflection of a cube is the cube of the opposite index, whose
diagonal is the reflection of its own), the grid coordinates ``(2 i - n) / n`` are exact
opposites, and the map is odd: the nodes of the sphere come in exact antipodal pairs.
Of the maps of the cube onto the ball, this one keeps the elements of the corners
fattest (the smallest quality of its elements stays about 0.25 under refinement, where
that of the elliptic map falls below 0.05). With 10-node elements, the mid-edge nodes of
the sphere are projected onto it: the faces of the surface are curved and the volume of
the mesh is that of the ball to a few parts in a million.

The mesh records its centre, radius and volume (``metadata``): the averages of the
solvers are taken over that volume (:attr:`~morphogen.mesh.tetra.TetMesh.box_volume`),
that of the polyhedron of the mesh, over which the average of the strain is exactly the
macroscopic strain under antipodal or kinematic conditions. Its surface bounds the
volume element (``whole``): the kinematic conditions apply there, the static conditions
there too.
"""

from __future__ import annotations

import numpy as np

from morphogen.mesh.conforming import background_mesh
from morphogen.mesh.tetra import TetMesh, element_volumes

#: The value of ``metadata["region"]`` of the meshes of a ball
BALL = "ball"


def _cube_to_ball(q: np.ndarray) -> np.ndarray:
    """The radial map of the cube ``[-1, 1]^3`` onto the unit ball: each point is moved
    along its ray by the ratio of its norms, ``x |x|_inf / |x|_2`` (odd, exactly)."""
    inf = np.abs(q).max(axis=1)
    two = np.linalg.norm(q, axis=1)
    ratio = np.divide(inf, two, out=np.ones_like(two), where=two > 0)
    return q * ratio[:, None]


def ball_mesh(
    radius: float = 0.5,
    divisions: int = 16,
    *,
    centre=(0.0, 0.0, 0.0),
    order: int = 1,
    phase: np.ndarray | int = 0,
) -> TetMesh:
    """A tetrahedral mesh of the ball of ``radius`` and ``centre``, symmetric with
    respect to its centre (the nodes of its sphere in antipodal pairs).

    ``divisions``: the number of elements across a diameter (the edge of the elements is
    about ``2 radius / divisions``); ``order``: 1 (4-node) or 2 (10-node elements, the
    sphere curved); ``phase``: the phase of every element, or of each one (an array in
    the order of the elements; see :func:`morphogen.rve.spherical.spherical_window` for
    the phases of a microstructure).
    """
    n = int(divisions)
    if n < 2:
        raise ValueError(f"ball_mesh: at least 2 divisions, got {divisions}")
    radius = float(radius)
    if not radius > 0:
        raise ValueError(f"ball_mesh: a positive radius, got {radius}")
    if order not in (1, 2):
        raise ValueError(f"ball_mesh: order 1 or 2, got {order}")
    centre = np.asarray(centre, dtype=float).reshape(3)
    _, tets, _, _ = background_mesh((n, n, n), (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    g = n + 1
    index = np.stack(np.unravel_index(np.arange(g**3), (g, g, g)), axis=1)
    q = (2.0 * index - n) / n  # exact opposites at opposite indices
    unit = _cube_to_ball(q)
    lower, upper = -np.ones(3), np.ones(3)
    mesh = TetMesh(unit, tets, np.zeros(len(tets), dtype=np.int64), lower, upper, whole=True)
    if order == 2:
        mesh = mesh.quadratic()
        nodes = mesh.nodes.copy()
        faces = mesh.outer_faces()
        mids = np.unique(faces[:, 3:])
        norms = np.linalg.norm(nodes[mids], axis=1)
        nodes[mids] /= norms[:, None]  # the mid-edge nodes of the sphere on it
        mesh = mesh._derived(nodes, mesh.elements)
    nodes = centre + radius * mesh.nodes
    volume = float(np.abs(element_volumes(nodes, mesh.elements)).sum())
    phases = np.broadcast_to(np.asarray(phase, dtype=np.int64), (mesh.n_elements,)).copy()
    return TetMesh(
        nodes,
        mesh.elements,
        phases,
        centre - radius,
        centre + radius,
        metadata={
            "region": BALL,
            "centre": [float(c) for c in centre],
            "radius": radius,
            "volume": volume,
            "divisions": n,
        },
        whole=True,
        outer=mesh.outer,
    )


def is_ball(mesh) -> bool:
    """Whether a mesh is that of a ball (:func:`ball_mesh`)."""
    return isinstance(mesh, TetMesh) and mesh.metadata.get("region") == BALL


def region_centre(mesh: TetMesh) -> np.ndarray:
    """The centre of the volume element of a mesh: that of its ball, or of its box."""
    centre = mesh.metadata.get("centre") if mesh.metadata.get("region") else None
    if centre is not None:
        return np.asarray(centre, dtype=float).reshape(3)
    return 0.5 * (mesh.lower + mesh.upper)
