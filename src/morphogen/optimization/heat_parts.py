"""The parts whose material is designed for the conduction of heat
(:mod:`morphogen.optimization.heat`): their finite elements, with one conductivity tensor per
element.

* :class:`GridPart`: a box, or the voxels of a mask in it, meshed by boxes of eight nodes, or
  by rectangles of four for a planar part (one element along z: a plate whose faces are
  insulated, uniform through its thickness);
* :class:`MeshPart`: a part from a CAD file, meshed by 4-node tetrahedra
  (:func:`morphogen.io.cad.mesh_cad`).

**Conditions.** Those of :mod:`morphogen.structures.thermal` (``temperature``, ``flux``,
``heat``, ``convection``, ``source``), steady. The heat must leave at one temperature: all the
temperatures held and those of the fluids are equal. With ``θ`` the temperature above it, the
problem is ``(K + H) θ = f`` with ``f`` the heat produced and received, and its compliance ``C
= f · θ`` is its own adjoint: ``dC/dK_e = - ∫_e ∇θ ⊗ ∇θ``. A grid selects the faces of its
elements by ``plane``, ``box``, ``sphere`` and ``normal``.

**The dual energy.** For any temperature field ``θ`` that vanishes where it is held and any
conductivity ``k``, ``C(k) >= 2 f·θ - ∫ ∇θ·k ∇θ - ∫ h θ²``, with equality at the solution.
:meth:`SimplexPart.dual` takes the worst conductivity that a volume of material can make. It
works on simplices, where the gradient of the nodal temperatures is uniform (the tetrahedra; for
a grid, :attr:`HeatPart.simplicial`: the six tetrahedra or the two triangles that split each
element, all in the same way), so that the value bounds every distribution of the material in
the part, whatever its scale, not only those of the mesh.
"""

from __future__ import annotations

import itertools
import math
from functools import cached_property

import numpy as np
import scipy.sparse as sp

__all__ = ["GridPart", "HeatPart", "HeatState", "MeshPart", "SimplexPart"]

#: The unknowns up to which a planar part is solved by factorization
PLANAR_DIRECT = 400_000


class HeatState:
    """The steady state of a part for the conductivities of its elements: the ``rise`` of the
    temperature of the nodes above that of the sinks, the ``compliance`` ``f · θ`` and the
    ``gram`` of the elements, ``∫_e ∇θ ⊗ ∇θ`` (n x d x d)."""

    def __init__(self, part: HeatPart, conductivity, rise):
        self.part = part
        self.conductivity = conductivity
        self.rise = rise
        self.compliance = float(part.load @ rise)

    @cached_property
    def gram(self) -> np.ndarray:
        return self.part.gram(self.rise)

    @cached_property
    def flux(self) -> np.ndarray:
        """The mean heat flux of each element, ``- k ∇θ`` (n x d)."""
        grad = self.part.mean_gradient(self.rise)
        return -np.einsum("eij,ej->ei", self.conductivity, grad)

    @property
    def temperature(self) -> np.ndarray:
        """The temperature of the nodes."""
        return self.rise + self.part.sink


class HeatPart:
    """What the design of a part asks of its finite elements (see the module). A subclass sets
    ``dims`` (2 or 3), ``nodes``, ``elements``, ``volumes``, ``centres``, ``load``,
    ``exchange``, ``held``, ``sink`` and :attr:`simplicial`, and :meth:`_element_matrices`,
    :meth:`gram` and :meth:`mean_gradient`."""

    dims: int
    nodes: np.ndarray
    elements: np.ndarray
    volumes: np.ndarray
    centres: np.ndarray
    load: np.ndarray
    exchange: sp.csr_matrix
    held: np.ndarray
    sink: float

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def volume(self) -> float:
        return float(self.volumes.sum())

    @cached_property
    def element_size(self) -> float:
        """The size of an element of the mean volume (the edge of a square or a cube)."""
        if self.dims == 2:
            return math.sqrt(self.volume / self.thickness / self.n_elements)
        return (self.volume / self.n_elements) ** (1.0 / 3.0)

    thickness: float = 1.0

    @cached_property
    def _pattern(self):
        """The unknown of each node (-1: held), and the place of each entry of the element
        matrices in the matrix of the unknowns."""
        free = np.ones(self.n_nodes, dtype=bool)
        free[self.held] = False
        used = np.zeros(self.n_nodes, dtype=bool)
        used[self.elements] = True
        free &= used
        unknown = np.full(self.n_nodes, -1, dtype=np.int64)
        n = int(free.sum())
        unknown[free] = np.arange(n)
        nn = self.elements.shape[1]
        local = unknown[self.elements]
        rows = np.repeat(local, nn, axis=1).ravel()
        cols = np.tile(local, (1, nn)).ravel()
        kept = np.flatnonzero((rows >= 0) & (cols >= 0))
        keys, place = np.unique(rows[kept] * n + cols[kept], return_inverse=True)
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(indptr, keys // max(n, 1) + 1, 1)
        kind = np.int32 if keys.size < 2**31 - 1 else np.int64
        indices, indptr = (keys % max(n, 1)).astype(kind), np.cumsum(indptr).astype(kind)
        exchange = self.exchange[free][:, free].tocsr() if self.exchange.nnz else None
        return free, kept, place.ravel(), indices, indptr, exchange

    def matrix(self, conductivity) -> sp.csr_matrix:
        """The matrix of the free nodes, exchanges included."""
        _, kept, place, indices, indptr, exchange = self._pattern
        ke = self._element_matrices(np.asarray(conductivity, dtype=float)).ravel()
        data = np.bincount(place, ke[kept], indices.size)
        n = indptr.size - 1
        out = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        return out if exchange is None else (out + exchange).tocsr()

    def solve(self, conductivity, *, tol: float = 1e-8, start=None) -> HeatState:
        """The steady state for the ``conductivity`` of each element (n x d x d, or n values
        for isotropic ones), from the rises ``start`` for an iterative solver."""
        from morphogen.homogenization.solvers import LinearSolver

        k = np.asarray(conductivity, dtype=float)
        if k.ndim == 1:
            k = k[:, None, None] * np.eye(self.dims)
        if k.shape != (self.n_elements, self.dims, self.dims):
            raise ValueError(f"conductivity: {self.n_elements} values or tensors of the "
                             f"dimension {self.dims}")  # fmt: skip
        matrix = self.matrix(k)
        free = self._pattern[0]
        planar = self.dims == 2 and matrix.shape[0] <= PLANAR_DIRECT
        solver = LinearSolver(matrix, method="direct" if planar else "auto", tol=tol,
                              near_null=np.ones((matrix.shape[0], 1)))  # fmt: skip
        rise = np.zeros(self.n_nodes)
        x0 = None if start is None else np.asarray(start)[free]
        rise[free], _ = solver.solve(self.load[free], x0=x0)
        return HeatState(self, k, rise)

    @property
    def simplicial(self) -> SimplexPart:
        """The part on simplices, for the dual energy (see the module)."""
        raise NotImplementedError

    def filter(self, radius: float) -> sp.csr_matrix:
        """The filter of a field of the elements: the mean over the ball of a ``radius`` (a
        length of the part) with the weights ``radius - distance`` times the volumes."""
        from scipy.spatial import cKDTree

        n = self.n_elements
        if not radius > 0:
            return sp.identity(n, format="csr")
        points = self.centres[:, : self.dims]
        near = cKDTree(points).sparse_distance_matrix(
            cKDTree(points), radius, output_type="coo_matrix"
        )
        weights = np.maximum(radius - near.data, 0.0) * self.volumes[near.col]
        out = sp.csr_matrix((weights, (near.row, near.col)), shape=(n, n))
        return sp.diags(1.0 / np.asarray(out.sum(axis=1)).ravel()) @ out

    # -- subclasses --------------------------------------------------------------------------

    def _element_matrices(self, conductivity) -> np.ndarray:
        raise NotImplementedError

    def gram(self, rise) -> np.ndarray:
        """``∫_e ∇θ ⊗ ∇θ`` of each element."""
        raise NotImplementedError

    def mean_gradient(self, rise) -> np.ndarray:
        """The mean gradient of the temperature in each element."""
        raise NotImplementedError


def _steady(conditions) -> list:
    from morphogen.structures.thermal import ThermalCondition

    out = [ThermalCondition.from_config(c, k) for k, c in enumerate(conditions)]
    for c in out:
        if not c.steady:
            raise ValueError(f"{c.label}: a value that does not vary in time (a steady state)")
    return out


def _common_sink(conditions) -> float:
    """The one temperature at which the heat leaves the part."""
    values = [c.at(0.0) for c in conditions if c.kind == "temperature"]
    values += [c.ambient_at(0.0) for c in conditions if c.kind == "convection"]
    if not values:
        raise ValueError("conditions: the heat must leave the part (temperature or convection)")
    if max(values) - min(values) > 1e-12 * max(1.0, *(abs(v) for v in values)):
        raise ValueError(
            f"conditions: one temperature for all the sinks, held or fluids (got "
            f"{sorted(set(values))}): between several, heat crosses the part even without a "
            "source, and the compliance is not what a design should reduce"
        )
    return float(values[0])


class GridPart(HeatPart):
    """A box of edges ``size`` cut into ``shape`` elements, or those of them where ``mask`` is
    true (see the module); ``nz = 1``: a planar part. ``conditions``: thermal conditions, or
    their mappings; ``origin``: the lower corner of the box."""

    def __init__(self, size, shape, conditions, *, mask=None, origin=(0.0, 0.0, 0.0)):
        self.size = tuple(float(v) for v in np.broadcast_to(size, (3,)))
        self.shape = tuple(int(n) for n in shape)
        self.origin = tuple(float(v) for v in origin)
        if len(self.shape) != 3 or min(self.shape[:2]) < 2 or self.shape[2] < 1:
            raise ValueError("shape: (nx, ny, nz) elements, two at least along x and y")
        if not min(self.size) > 0:
            raise ValueError("size: three positive edges")
        self.mask = np.ones(self.shape, dtype=bool) if mask is None else np.asarray(mask) > 0
        if self.mask.shape != self.shape or not self.mask.any():
            raise ValueError("mask: an image of the shape of the grid, with the part")
        self.planar = self.shape[2] == 1
        self.dims = 2 if self.planar else 3
        self.spacing = tuple(s / n for s, n in zip(self.size, self.shape, strict=True))
        self.thickness = self.size[2] if self.planar else 1.0
        self.conditions = _steady(conditions)
        self.sink = _common_sink(self.conditions)
        d = self.dims
        counts = [n + 1 for n in self.shape[:d]] + [1] * (3 - d)
        self._strides = (counts[1] * counts[2], counts[2], 1)
        grids = [np.arange(n) * h + o
                 for n, h, o in zip(counts, self.spacing, self.origin, strict=True)]  # fmt: skip
        self.nodes = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, 3)
        #: The place of each element in the grid
        self.cells = np.argwhere(self.mask)
        self._corners = np.array(list(itertools.product((0, 1), repeat=d)))
        first = self.cells @ np.array(self._strides) if d == 3 else (
            self.cells[:, 0] * self._strides[0] + self.cells[:, 1] * self._strides[1]
        )  # fmt: skip
        steps = self._corners @ np.array(self._strides[:d])
        self.elements = first[:, None] + steps[None, :]
        cell = float(np.prod(self.spacing[:d])) * self.thickness
        self.volumes = np.full(len(self.elements), cell)
        self.centres = np.asarray(self.origin) + (self.cells + 0.5) * np.asarray(self.spacing)
        self._gradients, self._weights = self._quadrature()
        self._boundary()

    def _quadrature(self):
        """The gradients of the shape functions at the Gauss points (q x corners x d), and
        the weights of the points."""
        d = self.dims
        h = np.asarray(self.spacing[:d])
        points = 0.5 + np.array(list(itertools.product((-1, 1), repeat=d))) / (2 * math.sqrt(3))
        grads = np.empty((len(points), len(self._corners), d))
        for q, x in enumerate(points):
            for a, corner in enumerate(self._corners):
                factors = np.where(corner, x, 1.0 - x)
                for i in range(d):
                    others = np.prod(np.delete(factors, i))
                    grads[q, a, i] = (1.0 if corner[i] else -1.0) / h[i] * others
        return grads, np.full(len(points), self.volumes[0] / len(points))

    def _boundary(self) -> None:
        """The loads, the exchanges and the nodes held, from the conditions; the same
        integrated on the simplices for the dual energy."""
        d = self.dims
        n = self.n_nodes
        padded = np.pad(self.mask, [(1, 1)] * d + [(0, 0)] * (3 - d))
        faces, corners, sizes = [], [], []
        across = np.array(list(itertools.product((0, 1), repeat=d - 1)))
        for axis in range(d):
            others = [a for a in range(d) if a != axis]
            area = float(np.prod([self.spacing[a] for a in others])) * self.thickness
            for side in (0, 1):
                beyond = np.roll(padded, 1 - 2 * side, axis=axis)
                inner = (slice(1, -1),) * d + (slice(None),) * (3 - d)
                cells = np.argwhere(self.mask & ~beyond[inner])
                if not len(cells):
                    continue
                offsets = np.zeros((len(across), 3), dtype=np.int64)
                offsets[:, axis] = side
                offsets[:, others] = across
                places = cells[:, None, :] + offsets[None]
                faces.append(places @ np.array([*self._strides[:d], *[0] * (3 - d)]))
                x = np.asarray(self.origin) + places * np.asarray(self.spacing)
                if self.planar:  # the edge drawn through the thickness
                    top = x.copy()
                    top[..., 2] = self.origin[2] + self.size[2]
                    x = np.concatenate([x, top], axis=1)
                normal = np.zeros(3)
                normal[axis] = 2 * side - 1
                corners.append((x, np.broadcast_to(normal, (len(x), 3))))
                sizes.append(np.full(len(cells), area))
        faces = np.concatenate(faces)
        points = np.concatenate([c[0] for c in corners])
        normals = np.concatenate([c[1] for c in corners])
        areas = np.concatenate(sizes)
        nn = faces.shape[1]
        # the matrices of a face of unit area: products of linear functions, or of the two
        # triangles that the diagonal of the face from its lowest corner cuts
        line = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
        mass = line if d == 2 else np.kron(line, line)
        split, share = mass, np.full(nn, 1.0 / nn)
        if d == 3:
            split, share = np.zeros((4, 4)), np.zeros(4)
            for triangle in ((0, 1, 3), (0, 2, 3)):
                split[np.ix_(triangle, triangle)] += 0.5 * (np.ones((3, 3)) + np.eye(3)) / 12.0
                share[list(triangle)] += 0.5 / 3.0
        self.load, simplex_load = np.zeros(n), np.zeros(n)
        exchange, simplex_exchange = sp.csr_matrix((n, n)), sp.csr_matrix((n, n))
        held = np.zeros(n, dtype=bool)
        order = math.factorial(d)
        simplex_nodes = self._corner_paths()
        for c in self.conditions:
            value = c.at(0.0)
            if c.kind == "source":
                if c.where is not None:
                    raise ValueError(f"{c.label}: a source of the whole part (a grid)")
                np.add.at(self.load, self.elements,
                          value * self.volumes[:, None] / self.elements.shape[1])  # fmt: skip
                weight = np.bincount(simplex_nodes.ravel(), minlength=2**d) / (order * (d + 1))
                np.add.at(simplex_load, self.elements, value * self.volumes[:, None] * weight)
                continue
            chosen = self._selected(c, points, normals)
            nodes, area = faces[chosen], areas[chosen]
            if c.kind == "temperature":
                held[nodes] = True
            elif c.kind in ("flux", "heat"):
                q = value if c.kind == "flux" else value / float(area.sum())
                np.add.at(self.load, nodes, q * area[:, None] / nn)
                np.add.at(simplex_load, nodes, q * area[:, None] * share)
            else:
                rows = np.repeat(nodes, nn, axis=1).ravel()
                cols = np.tile(nodes, (1, nn)).ravel()
                for unit, add in ((mass, "exact"), (split, "simplex")):
                    data = (value * area[:, None, None] * unit).ravel()
                    matrix = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
                    if add == "exact":
                        exchange = exchange + matrix
                    else:
                        simplex_exchange = simplex_exchange + matrix
        self.exchange = exchange
        self.held = np.flatnonzero(held)
        self._simplex_terms = (simplex_load, simplex_exchange)

    def _selected(self, c, points, normals) -> np.ndarray:
        """The boundary faces that a condition acts on."""
        from morphogen.structures.conditions import PLANE_TOLERANCE, _in_box, _on_plane

        spec = {k for k, v in c.where.to_dict().items() if v is not None}
        if spec - {"plane", "box", "sphere", "normal", "angle"}:
            raise ValueError(f"{c.label}: a grid selects its faces by plane, box, sphere and "
                             f"normal, not by {', '.join(sorted(spec))}")  # fmt: skip
        lower = np.asarray(self.origin)
        upper = lower + np.asarray(self.size)
        slack = PLANE_TOLERANCE * float(np.linalg.norm(upper - lower))
        mask = np.ones(len(points), dtype=bool)
        if c.where.plane is not None:
            mask &= np.all(_on_plane(points, c.where.plane, lower, upper, slack), axis=1)
        if c.where.box is not None:
            mask &= np.all(_in_box(points, c.where.box, slack), axis=1)
        if c.where.sphere is not None:
            centre = np.asarray(c.where.sphere["center"])
            distance = np.linalg.norm(points - centre, axis=2)
            mask &= np.all(distance <= float(c.where.sphere["radius"]) + slack, axis=1)
        if c.where.normal is not None:
            direction = np.asarray(c.where.normal) / np.linalg.norm(c.where.normal)
            mask &= normals @ direction >= np.cos(np.radians(c.where.angle))
        if not mask.any():
            raise ValueError(f"{c.label}: the selection ({c.where.describe()}) holds no face of "
                             "the part (whole faces of its elements)")  # fmt: skip
        return mask

    def _corner_paths(self) -> np.ndarray:
        """The corners of the simplices of an element (Kuhn 1960): the paths along its edges
        from its lowest corner to its highest."""
        d = self.dims
        out = []
        for order in itertools.permutations(range(d)):
            corner = [0] * d
            path = [0]
            for axis in order:
                corner[axis] = 1
                path.append(sum(v << (d - 1 - a) for a, v in enumerate(corner)))
            out.append(path)
        return np.array(out)

    @cached_property
    def simplicial(self) -> SimplexPart:
        d = self.dims
        h = np.asarray(self.spacing[:d])
        paths = self._corner_paths()
        grads = []
        for path in paths:
            x = self._corners[path] * h
            inverse = np.linalg.inv((x[1:] - x[0]).T)  # the gradients of the last d functions
            grads.append(np.vstack([-inverse.sum(axis=0), inverse]))
        m = len(paths)
        load, exchange = self._simplex_terms
        return SimplexPart(
            self.nodes, self.elements[:, paths].reshape(-1, d + 1),
            np.tile(np.array(grads), (self.n_elements, 1, 1)), np.repeat(self.volumes / m, m),
            load=load, exchange=exchange, held=self.held, sink=self.sink,
            thickness=self.thickness, owner=np.repeat(np.arange(self.n_elements), m),
        )  # fmt: skip

    def _element_matrices(self, conductivity) -> np.ndarray:
        g, w = self._gradients, self._weights
        unit = np.einsum("q,qai,qbj->ijab", w, g, g)
        return np.einsum("eij,ijab->eab", conductivity, unit)

    def gram(self, rise) -> np.ndarray:
        g, w = self._gradients, self._weights
        grads = np.einsum("qai,ea->eqi", g, np.asarray(rise)[self.elements])
        return np.einsum("q,eqi,eqj->eij", w, grads, grads)

    def mean_gradient(self, rise) -> np.ndarray:
        mean = np.einsum("q,qai->ai", self._weights, self._gradients) / self._weights.sum()
        return np.asarray(rise)[self.elements] @ mean

    def refined(self, factor: int) -> GridPart:
        """The part on a grid ``factor`` times as fine (in the plane for a planar part)."""
        f = int(factor)
        if f < 1:
            raise ValueError("factor: a positive integer")
        shape, mask = [], self.mask
        for a, n in enumerate(self.shape):
            k = 1 if self.planar and a == 2 else f
            shape.append(n * k)
            mask = np.repeat(mask, k, axis=a)
        return GridPart(self.size, shape, self.conditions, mask=mask, origin=self.origin)

    def image(self, values, name: str = "density"):
        """A field of the elements (one value each) as an image of the grid, zero out of the
        part."""
        from morphogen.image import VoxelImage

        data = np.zeros(self.shape, dtype=np.float32)
        data[self.mask] = np.asarray(values, dtype=np.float32)
        return VoxelImage(data, self.spacing, self.origin, name=name)


class SimplexPart(HeatPart):
    """A part on simplices (triangles or tetrahedra): the ``gradients`` of the linear functions
    of the corners of each (s x (d + 1) x d), their ``volumes``, the ``load``, the ``exchange``
    matrix and the nodes ``held``; ``owner``: the element of the part that each comes from."""

    def __init__(self, nodes, elements, gradients, volumes, *, load, exchange, held, sink=0.0,
                 thickness: float = 1.0, owner=None):  # fmt: skip
        self.nodes = np.asarray(nodes, dtype=float)
        self.elements = np.asarray(elements, dtype=np.int64)
        self._gradients = np.asarray(gradients, dtype=float)
        self.volumes = np.asarray(volumes, dtype=float)
        self.dims = self._gradients.shape[2]
        self.centres = self.nodes[self.elements].mean(axis=1)
        self.load, self.exchange = np.asarray(load, dtype=float), exchange
        self.held = np.asarray(held, dtype=np.int64)
        self.sink, self.thickness = float(sink), float(thickness)
        self.owner = np.arange(len(self.elements)) if owner is None else np.asarray(owner)

    @property
    def simplicial(self) -> SimplexPart:
        return self

    def _element_matrices(self, conductivity) -> np.ndarray:
        g = self._gradients
        flux = np.einsum("eij,ebj->ebi", conductivity, g)
        return np.einsum("e,eai,ebi->eab", self.volumes, g, flux)

    def mean_gradient(self, rise) -> np.ndarray:
        return np.einsum("eai,ea->ei", self._gradients, np.asarray(rise)[self.elements])

    def gram(self, rise) -> np.ndarray:
        g = self.mean_gradient(rise)
        return self.volumes[:, None, None] * g[:, :, None] * g[:, None, :]

    def dual(self, rise, low, high, volume: float) -> float:
        """The lower bound of the compliance that the temperatures ``rise`` give (see the
        module): of every structure whose material, of conductivity ``high`` in a matrix
        ``low`` (d x d tensors, ``high >= low``), fills the ``volume`` at most. The field is
        scaled to the largest bound that it gives."""
        rise = np.asarray(rise, dtype=float).copy()
        rise[self.held] = 0.0
        g = self.mean_gradient(rise)
        base = np.einsum("si,ij,sj->s", g, low, g)
        gain = np.einsum("si,ij,sj->s", g, np.asarray(high) - np.asarray(low), g)
        order = np.argsort(-gain)
        filled = np.cumsum(self.volumes[order])
        taken = np.clip(volume - (filled - self.volumes[order]), 0.0, self.volumes[order])
        energy = float(base @ self.volumes + gain[order] @ taken)
        energy += float(rise @ (self.exchange @ rise))
        work = float(self.load @ rise)
        return work * work / energy if energy > 0 and work > 0 else 0.0


class MeshPart(SimplexPart):
    """A part meshed by 4-node tetrahedra (see the module): ``mesh`` the
    :class:`~morphogen.io.cad.CadMesh` of its solids, designed together; ``conditions``: those
    of :class:`~morphogen.structures.thermal.ThermalProblem`."""

    def __init__(self, mesh, conditions):
        from morphogen.structures.material import EffectiveMaterial
        from morphogen.structures.thermal import ThermalProblem

        if mesh.order != 1:
            raise ValueError("mesh: 4-node tetrahedra (order 1), of uniform gradients")
        unit = EffectiveMaterial.isotropic(1.0, 0.3, conductivity=1.0)
        self.conditions = _steady(conditions)
        self.problem = ThermalProblem(mesh, unit, self.conditions)
        self.cad = mesh
        nodes = mesh.mesh.nodes
        elements = np.asarray(mesh.mesh.elements, dtype=np.int64)
        edges = nodes[elements[:, 1:]] - nodes[elements[:, :1]]
        inverse = np.linalg.inv(edges.transpose(0, 2, 1))
        gradients = np.concatenate([-inverse.sum(axis=1, keepdims=True), inverse], axis=1)
        _, parts = self.problem.loads()
        exchanged = {c.label for c in self.problem.conditions if c.kind == "convection"}
        load = np.zeros(len(nodes))
        for label, vector in parts.items():
            if label not in exchanged:  # the rises are above the fluid
                load += vector
        held = list(self.problem.held().values())
        super().__init__(
            nodes, elements, gradients, np.abs(np.linalg.det(edges)) / 6.0,
            load=load, exchange=self.problem.exchange()[0],
            held=np.unique(np.concatenate(held)) if held else np.zeros(0, dtype=np.int64),
            sink=_common_sink(self.conditions),
        )  # fmt: skip
