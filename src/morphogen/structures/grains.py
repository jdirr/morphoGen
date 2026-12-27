"""The grains of a part: where they are, how large, the stress of each from the homogenized
analysis of the part, and the law of the largest.

**The part as a polycrystal.** The analysis of a part (:mod:`morphogen.structures.problem`)
with the effective behaviour of a :class:`~morphogen.homogenization.localization.Polycrystal`
gives the macroscopic strain in every element; the grains themselves are not meshed. The
strain and the stress of each grain follow from the macroscopic strain averaged over it: the
self-consistent estimate and the interactions with its neighbours (:func:`grain_stresses`)::

    alloy = Polycrystal(Material.cubic(259.6e3, 179.0e3, 109.6e3))
    result = analyze(mesh, alloy.effective(), conditions)
    grains = part_grains(mesh, 0.5, polycrystal=alloy, seed=1)     # 0.5 mm on average
    stresses = grain_stresses(result, grains)
    stresses.highest(10)

**The grains** (:func:`part_grains`). Their centres are drawn in the mesh of the part, a hard
core apart (random sequential addition), as many as the size asks for: a grain of diameter
``D`` has the volume of a ball of that diameter. The size is a number, a function of the
position or the values at the nodes, for instance finer grains near the surface
(:func:`graded_size`): the centres are then drawn with a density ``6 / (π D³)`` and their
distances follow the local size. Each point of the part belongs to the nearest centre
(Voronoi cells cut by the surface); the volumes, the centroids and the elements that a grain
covers are measured on points spread over the elements, ``samples`` per grain on average. A
mesh whose elements know their grain (:func:`morphogen.mesh.grains.grain_mesh`) gives
them exactly (:meth:`PartGrains.of_mesh`).

**The largest** (:func:`largest_grain`). A part may hold more grains than one can draw, and
another part has other grains. With ``n_e = V_e / V_g`` grains in the element ``e`` and
``P_e(s)`` the probability that a grain drawn in the texture has a stress below ``s`` there,

    P(no grain above s) = Π_e P_e(s)^n_e.

The self-consistent stress of a grain depends on its orientation alone and is bounded: the
largest of a large part is that of the worst orientation at the most loaded place. The
neighbours spread it further; ``scatter`` is the standard deviation, relative, of that spread
(:func:`neighbour_scatter`), taken log-normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen.homogenization.localization import REACH, Polycrystal
from morphogen.mesh.distance import _closest
from morphogen.mesh.tetra import tet_volumes
from morphogen.orientations import euler_to_matrix
from morphogen.seeding import make_rng
from morphogen.structures.material import von_mises

__all__ = [
    "HARD_CORE",
    "GrainStresses",
    "LargestGrain",
    "PartGrains",
    "boundary_distance",
    "graded_size",
    "grain_stresses",
    "hard_core_points",
    "largest_grain",
    "neighbour_scatter",
    "part_grains",
]

#: The least distance of two centres, relative to the mean of their diameters
HARD_CORE = 0.6
#: The points spread over the part for each grain
SAMPLES = 200
#: The values of the stress at which the law of the largest is computed
_LEVELS = 400


# -- the size of the grains --------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _nearest_triangle(points, triangles, candidates, out):
    for i in prange(len(points)):
        best = np.inf
        for k in range(candidates.shape[1]):
            t = triangles[candidates[i, k]]
            d2 = _closest(points[i, 0], points[i, 1], points[i, 2], t[0], t[1], t[2])
            best = min(best, d2)
        out[i] = math.sqrt(best)


def boundary_distance(mesh, points=None, faces=None) -> np.ndarray:
    """The distance of points (n x 3; the nodes of the mesh by default) to the surface of a
    part (:class:`~morphogen.io.cad.CadMesh`), or to some of its CAD ``faces`` (their
    numbers)."""
    x = mesh.mesh.nodes if points is None else np.asarray(points, dtype=float).reshape(-1, 3)
    keep = slice(None) if faces is None else mesh.triangles(faces)
    corners = mesh.mesh.nodes[mesh.faces[keep][:, :3]]
    if not len(corners):
        raise ValueError(f"boundary_distance: no face among {faces}")
    corners = np.ascontiguousarray(corners)
    centres = corners.mean(axis=1)
    # the nearest triangle has its centre within its own radius of the nearest distance: the
    # triangles whose centres are nearest, as many as it takes for the widest of them
    radius = float(np.linalg.norm(corners - centres[:, None], axis=2).max())
    tree = cKDTree(centres)
    out = np.empty(len(x))
    todo = np.arange(len(x))
    k = min(16, len(centres))
    while len(todo):
        near, index = tree.query(x[todo], k=k, workers=settings.workers())
        near, index = near.reshape(len(todo), -1), index.reshape(len(todo), -1)
        found = np.empty(len(todo))
        _nearest_triangle(
            np.ascontiguousarray(x[todo]), corners, np.ascontiguousarray(index), found
        )
        out[todo] = found
        if k == len(centres):
            break
        todo = todo[near[:, -1] < found + radius]  # (a farther centre could be nearer)
        k = min(4 * k, len(centres))
    return out


def graded_size(mesh, surface: float, core: float, depth: float, faces=None) -> np.ndarray:
    """A grain size graded from the surface of the part (or from some of its CAD ``faces``):
    ``surface`` there, ``core`` from ``depth`` inwards, linear in the distance between; its
    values at the nodes of the mesh."""
    if not (surface > 0 and core > 0 and depth > 0):
        raise ValueError("graded_size: the two sizes and the depth positive")
    share = np.minimum(boundary_distance(mesh, faces=faces) / float(depth), 1.0)
    return float(surface) + (float(core) - float(surface)) * share


def _nodal_size(mesh, size) -> np.ndarray:
    nodes = mesh.mesh.nodes
    values = np.asarray(size(nodes.copy()) if callable(size) else size, dtype=float)
    if values.ndim == 0:
        values = np.full(len(nodes), float(values))
    values = values.reshape(-1)
    if values.shape != (len(nodes),) or not np.all(values > 0.0) or not np.all(np.isfinite(values)):
        raise ValueError(
            "size: a positive number, one per node of the mesh, or a function of the positions"
        )
    return values


def _expected(mesh, nodal, own, volume) -> np.ndarray:
    """The expected number of grains in each of the elements ``own``: the integral of
    ``6 / (π D³)``, the size linear between the corners."""
    from morphogen.structures.problem import TET_POINTS, TET_WEIGHTS

    corners = nodal[mesh.elements[own, :4]]
    return 6.0 / math.pi * volume * ((corners @ TET_POINTS.T) ** -3.0 @ TET_WEIGHTS)


# -- the centres -------------------------------------------------------------------------------


@njit(cache=True)
def _add(
    points,
    sizes,
    wanted,
    hard_core,
    lower,
    cell,
    shape,
    period,
    head,
    following,
    kept,
    kept_sizes,
    count,
):
    """Random sequential addition of ``points`` (of diameters ``sizes``) to the ``count``
    first of ``kept``, up to ``wanted``."""
    for i in range(len(points)):
        if count >= wanted:
            break
        c0 = min(int((points[i, 0] - lower[0]) / cell[0]), shape[0] - 1)
        c1 = min(int((points[i, 1] - lower[1]) / cell[1]), shape[1] - 1)
        c2 = min(int((points[i, 2] - lower[2]) / cell[2]), shape[2] - 1)
        free = True
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    k0, k1, k2 = c0 + a, c1 + b, c2 + c
                    if period > 0.0:
                        k0, k1, k2 = k0 % shape[0], k1 % shape[1], k2 % shape[2]
                    elif (
                        k0 < 0
                        or k1 < 0
                        or k2 < 0
                        or k0 >= shape[0]
                        or k1 >= shape[1]
                        or k2 >= shape[2]
                    ):
                        continue
                    j = head[k0, k1, k2]
                    while j >= 0 and free:
                        d2 = 0.0
                        for r in range(3):
                            d = points[i, r] - kept[j, r]
                            if period > 0.0:
                                d -= period * np.round(d / period)
                            d2 += d * d
                        least = 0.5 * hard_core * (sizes[i] + kept_sizes[j])
                        free = d2 >= least * least
                        j = following[j]
                    if not free:
                        break
                if not free:
                    break
            if not free:
                break
        if free:
            kept[count] = points[i]
            kept_sizes[count] = sizes[i]
            following[count] = head[c0, c1, c2]
            head[c0, c1, c2] = count
            count += 1
    return count


def _sequential(
    draw,
    wanted: int,
    hard_core: float,
    lower,
    upper,
    largest: float,
    period: float = 0.0,
    rounds: int = 400,
):
    """``wanted`` points a hard core apart, from candidates ``draw(n)`` (points, sizes)."""
    extent = np.maximum(np.asarray(upper) - np.asarray(lower), 1e-300)
    width = max(hard_core * largest, 1e-12 * float(extent.max()))
    shape = np.clip(np.floor(extent / width), 1, 256).astype(np.int64)
    if period > 0.0:
        shape = np.maximum(shape, 1)
        if np.any(shape < 3):  # (three cells at least, or a neighbour is met twice)
            shape[:] = 1
    head = np.full(tuple(shape), -1, dtype=np.int64)
    following = np.full(wanted, -1, dtype=np.int64)
    kept, sizes, count = np.empty((wanted, 3)), np.empty(wanted), 0
    for _ in range(rounds):
        points, diameters = draw(max(2 * (wanted - count), 256))
        count = _add(
            points,
            diameters,
            wanted,
            hard_core,
            np.asarray(lower, dtype=float),
            extent / shape,
            shape,
            float(period),
            head,
            following,
            kept,
            sizes,
            count,
        )
        if count >= wanted:
            return kept, sizes
    raise ValueError(
        f"grains: {count} of {wanted} centres placed at a hard core of {hard_core:g} "
        "diameters: a smaller one leaves room for the others"
    )


def hard_core_points(n: int, hard_core: float = HARD_CORE, *, seed=None) -> np.ndarray:
    """``n`` points of the periodic unit cube, ``hard_core`` mean diameters apart at least
    (the diameter of the ball of volume ``1 / n``)."""
    rng, _ = make_rng(seed)
    diameter = (6.0 / (math.pi * n)) ** (1.0 / 3.0)
    return _sequential(
        lambda m: (rng.random((m, 3)), np.full(m, diameter)),
        int(n),
        hard_core,
        np.zeros(3),
        np.ones(3),
        diameter,
        period=1.0,
    )[0]


# -- the grains --------------------------------------------------------------------------------


@dataclass
class PartGrains:
    """The grains of a part: the ``centres`` (centroids, n x 3), the ``volumes``, the crystal
    ``orientations`` (Euler angles of Bunge, degrees), the volume of each grain in each element
    (``overlap``: a sparse matrix, grains x elements), the grains that touch the ``surface`` of
    the part (a mask), and the ``seeds`` of their cells (None for those of a mesh)."""

    centres: np.ndarray
    volumes: np.ndarray
    orientations: np.ndarray
    overlap: sp.csr_matrix = field(repr=False)
    surface: np.ndarray = field(repr=False)
    seeds: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.volumes)

    @property
    def diameters(self) -> np.ndarray:
        """The diameters of the balls of the same volumes."""
        return np.cbrt(6.0 * self.volumes / math.pi)

    def means(self, values) -> np.ndarray:
        """The means over each grain of values of the elements (elements x ...)."""
        v = np.asarray(values, dtype=float)
        flat = self.overlap @ v.reshape(len(v), -1)
        return (flat / self.volumes[:, None]).reshape((len(self), *v.shape[1:]))

    @classmethod
    def of_mesh(cls, mesh, orientations=None, *, solids=None) -> PartGrains:
        """The grains of a mesh whose elements know them (``mesh.mesh.cell``), their
        orientations those of the mesh by default; ``solids``: those of some solids (their
        indices)."""
        tets = mesh.mesh
        if tets.cell is None:
            raise ValueError("of_mesh: the mesh of the grains (the grain of each element)")
        angles = tets.orientations if orientations is None else orientations
        if angles is None:
            raise ValueError("of_mesh: the orientations of the grains")
        angles = np.asarray(angles, dtype=float).reshape(-1, 3)
        n, m = len(angles), tets.n_elements
        v = np.abs(tet_volumes(tets.nodes, tets.elements))
        if solids is not None:
            v = v * np.isin(tets.phase, solids)
        overlap = sp.csr_matrix((v, (tets.cell, np.arange(m))), shape=(n, m))
        touched = np.zeros(n, dtype=bool)
        touched[tets.cell[mesh.elements]] = True
        middle = tets.nodes[tets.elements[:, :4]].mean(axis=1)
        return cls._made(overlap, overlap @ middle, angles, touched, None)

    @classmethod
    def _made(cls, overlap, moments, orientations, surface, seeds) -> PartGrains:
        """The grains that hold a volume."""
        volumes = np.asarray(overlap.sum(axis=1)).ravel()
        keep = volumes > 0.0
        return cls(
            moments[keep] / volumes[keep, None],
            volumes[keep],
            orientations[keep],
            overlap[keep].tocsr(),
            surface[keep],
            None if seeds is None else seeds[keep],
        )


def _spread(corners, counts, rng) -> tuple[np.ndarray, np.ndarray]:
    """Points spread uniformly in simplices (k x (d + 1) x 3), ``counts`` in each, and the
    simplex of each."""
    owner = np.repeat(np.arange(len(corners)), counts)
    shares = rng.exponential(size=(len(owner), corners.shape[1]))
    shares /= shares.sum(axis=1, keepdims=True)
    return np.einsum("pa,pad->pd", shares, corners[owner]), owner


def part_grains(
    mesh,
    size,
    *,
    polycrystal=None,
    orientations=None,
    centres=None,
    solids=None,
    hard_core: float = HARD_CORE,
    samples: int = SAMPLES,
    seed=None,
) -> PartGrains:
    """The grains of a part (:class:`PartGrains`, see the module): ``mesh`` its
    :class:`~morphogen.io.cad.CadMesh` (its elements may be larger than the grains), ``size``
    the mean diameter (a number, one per node, or a function of the positions; see
    :func:`graded_size`), their orientations drawn in the texture of the ``polycrystal`` (a
    uniform one without it) or given, their ``centres`` drawn ``hard_core`` diameters apart or
    given, in some of the ``solids`` (indices or names; all by default)."""
    from morphogen.structures.problem import _solid_indices

    rng, _ = make_rng(seed)
    tets = mesh.mesh
    nodal = _nodal_size(mesh, size) if size is not None else None
    chosen = _solid_indices(mesh, solids)
    own = (
        np.arange(tets.n_elements)
        if chosen is None
        else np.flatnonzero(np.isin(tets.phase, chosen))
    )
    corners = tets.elements[own, :4]
    volume = np.abs(tet_volumes(tets.nodes, tets.elements))[own]
    if centres is None:
        if nodal is None:
            raise ValueError("part_grains: the size of the grains, or their centres")
        wanted = max(round(_expected(tets, nodal, own, volume).sum()), 1)
        # an element by the density of its smallest size, then a point of it by the local one
        smallest = nodal[corners].min(axis=1)
        share = np.cumsum(volume / smallest**3)
        share /= share[-1]

        def draw(m):
            e = np.minimum(np.searchsorted(share, rng.random(m)), len(own) - 1)
            b = rng.exponential(size=(m, 4))
            b /= b.sum(axis=1, keepdims=True)
            d = np.einsum("pa,pa->p", b, nodal[corners[e]])
            keep = rng.random(m) < (smallest[e] / d) ** 3
            return np.einsum("pa,pad->pd", b, tets.nodes[corners[e]])[keep], d[keep]

        used = tets.nodes[np.unique(corners)]
        seeds, _ = _sequential(
            draw,
            wanted,
            float(hard_core),
            used.min(axis=0),
            used.max(axis=0),
            float(nodal[corners].max()),
        )
    else:
        seeds = np.asarray(centres, dtype=float).reshape(-1, 3)
    n = len(seeds)
    if orientations is None:
        chosen_texture = polycrystal
        if chosen_texture is None:
            from morphogen.orientations import random_orientations

            angles = random_orientations(rng, n)
        else:
            angles = chosen_texture.draw(rng, n)
    else:
        angles = np.asarray(orientations, dtype=float).reshape(-1, 3)
        if len(angles) != n:
            raise ValueError(f"orientations: one for each of the {n} grains, got {len(angles)}")
    tree = cKDTree(seeds)
    counts = np.maximum(np.round(samples * n * volume / volume.sum()).astype(np.int64), 1)
    points, element = _spread(tets.nodes[corners], counts, rng)
    grain = tree.query(points, workers=settings.workers())[1]
    weight = (volume / counts)[element]
    overlap = sp.coo_matrix((weight, (grain, own[element])), shape=(n, tets.n_elements)).tocsr()
    moments = np.stack([np.bincount(grain, weight * points[:, k], n) for k in range(3)], axis=1)
    touched = np.zeros(n, dtype=bool)
    faces = mesh.faces[np.isin(mesh.elements, own)][:, :3]
    if len(faces):
        triangles = tets.nodes[faces]
        area = 0.5 * np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
        )
        # as dense as the points of the volume
        spacing2 = (volume.sum() / (samples * n)) ** (2.0 / 3.0)
        dense = np.maximum(np.round(area / spacing2).astype(np.int64), 1)
        touched[tree.query(_spread(triangles, dense, rng)[0], workers=settings.workers())[1]] = True
    return PartGrains._made(overlap, moments, angles, touched, seeds)


# -- their stresses ----------------------------------------------------------------------------


@dataclass
class GrainStresses:
    """The mean ``strain`` (engineering shears) and ``stress`` of each grain of a part (n x 6,
    Voigt's order, axes of the part; see :func:`grain_stresses`), the macroscopic ones over
    each grain (None for a mesh of the grains analysed alone), their change of temperature, and
    the iterations of the interactions."""

    grains: PartGrains = field(repr=False)
    polycrystal: Polycrystal = field(repr=False)
    strain: np.ndarray = field(repr=False)
    stress: np.ndarray = field(repr=False)
    macro_strain: np.ndarray | None = field(repr=False)
    macro_stress: np.ndarray | None = field(repr=False)
    changes: np.ndarray | None = field(default=None, repr=False)
    iterations: int = 0

    def __len__(self) -> int:
        return len(self.stress)

    @property
    def von_mises(self) -> np.ndarray:
        """The von Mises stress of the mean stress of each grain."""
        return von_mises(self.stress)

    @property
    def macro_von_mises(self) -> np.ndarray | None:
        """That of the macroscopic stress over each grain (None without it)."""
        return None if self.macro_stress is None else von_mises(self.macro_stress)

    def resolved_shears(self, family: str = "octahedral", c_over_a: float | None = None):
        """The resolved shear stress of each slip system of a ``family``
        (:func:`~morphogen.homogenization.crystal.slip_systems`) in each grain (n x systems),
        and the normal stress on its plane."""
        from morphogen.homogenization.crystal import slip_systems

        normals, directions = slip_systems(family, c_over_a)
        g = euler_to_matrix(self.grains.orientations)
        n = np.einsum("sk,gki->gsi", normals, g)
        m = np.einsum("sk,gki->gsi", directions, g)
        s = self.stress[:, [[0, 5, 4], [5, 1, 3], [4, 3, 2]]]
        traction = np.einsum("gij,gsj->gsi", s, n)
        return np.einsum("gsi,gsi->gs", traction, m), np.einsum("gsi,gsi->gs", traction, n)

    def measure(self, name: str = "von_mises", c_over_a: float | None = None) -> np.ndarray:
        """One value per grain: ``von_mises``, ``principal`` (the largest principal stress), or
        the largest resolved shear stress of a family of slip systems (its name)."""
        if name == "von_mises":
            return self.von_mises
        if name == "principal":
            return np.linalg.eigvalsh(self.stress[:, [[0, 5, 4], [5, 1, 3], [4, 3, 2]]])[:, 2]
        return np.abs(self.resolved_shears(name, c_over_a)[0]).max(axis=1)

    def highest(self, count: int = 10, measure: str = "von_mises") -> list[dict]:
        """The ``count`` grains of the largest ``measure``: their index, centre, diameter,
        orientation, whether they touch the surface, value and macroscopic von Mises stress."""
        values = self.measure(measure)
        macro = self.macro_von_mises
        diameters = self.grains.diameters
        chosen = np.argsort(values)[::-1][: int(count)]
        return [
            {
                "grain": int(k),
                "centre": self.grains.centres[k].tolist(),
                "diameter": float(diameters[k]),
                "orientation": self.grains.orientations[k].tolist(),
                "surface": bool(self.grains.surface[k]),
                measure: float(values[k]),
                **({} if macro is None else {"macro_von_mises": float(macro[k])}),
            }
            for k in chosen
        ]

    def summary(self, count: int = 5) -> dict:
        """The number of grains, their size, the spread of their stresses and the highest."""
        vm, macro = self.von_mises, self.macro_von_mises
        v = self.grains.volumes / self.grains.volumes.sum()
        out = {
            "grains": len(self),
            "mean_diameter": float(self.grains.diameters.mean()),
            "surface_grains": int(self.grains.surface.sum()),
            "von_mises": {"mean": float(v @ vm), "max": float(vm.max())},
        }
        if macro is not None:
            ratio = vm / np.maximum(macro, 1e-300)
            out["macro_von_mises"] = {"mean": float(v @ macro), "max": float(macro.max())}
            out["ratio"] = {"mean": float(ratio.mean()), "deviation": float(ratio.std())}
        return {**out, "iterations": self.iterations, "highest": self.highest(count)}

    def table(self) -> dict[str, np.ndarray]:
        """The grains as columns: centre, diameter, orientation, surface, stress (six
        components), von Mises stress and that of the macroscopic stress."""
        g = self.grains
        out = {name: g.centres[:, k] for k, name in enumerate("xyz")}
        out["diameter"] = g.diameters
        out.update({f"phi{k}": g.orientations[:, i] for i, k in enumerate(("1", "", "2"))})
        out["surface"] = g.surface.astype(np.int64)
        names = ("s11", "s22", "s33", "s23", "s31", "s12")
        out.update({name: self.stress[:, k] for k, name in enumerate(names)})
        out["von_mises"] = self.von_mises
        if self.macro_stress is not None:
            out["macro_von_mises"] = self.macro_von_mises
        return out

    def write(self, path):
        """The grains (:meth:`table`) in a table (``.csv``, or any format of
        :func:`morphogen.io.tables.write_table`)."""
        from morphogen.io.tables import write_table

        return write_table(path, self.table())


def _polycrystal_of(result, solids) -> Polycrystal:
    """The polycrystal of the solids that hold the grains."""
    found = {id(m.cell): m for k, m in enumerate(result.problem.materials) if k in solids}
    cells = [m.cell for m in found.values()]
    if len(cells) != 1 or not isinstance(cells[0], Polycrystal):
        raise ValueError(
            "grain_stresses: the solids of the grains made of one polycrystal "
            "(Polycrystal.effective())"
        )
    (material,) = found.values()
    if not np.allclose(material.rotation, np.eye(3), rtol=0, atol=1e-12):
        raise ValueError(
            "grain_stresses: the texture of the polycrystal in the axes of the part, "
            "without a rotation of its material"
        )
    return cells[0]


def grain_stresses(
    result, grains: PartGrains, *, neighbours: bool = True, reach: float = REACH
) -> GrainStresses:
    """The mean stress of each of the ``grains`` of a part from its homogenized analysis
    (``result``, a :class:`~morphogen.structures.problem.StructuralResult` whose material is
    ``Polycrystal.effective()``; see the module): with the interactions of the ``neighbours``
    within ``reach`` diameters, or the self-consistent estimate alone."""
    held = np.unique(grains.overlap.indices)
    if grains.overlap.shape[1] != result.mesh.n_elements:
        raise ValueError("grain_stresses: the grains of the mesh of the analysis")
    polycrystal = _polycrystal_of(result, set(np.unique(result.mesh.phase[held]).tolist()))
    strain = grains.means(result.strains(engineering=True))
    changes = result.problem.element_changes()
    if changes is not None:
        changes = grains.means(changes)
    near = (
        {"centres": grains.centres, "volumes": grains.volumes, "reach": reach} if neighbours else {}
    )
    solved = polycrystal.localize(strain, grains.orientations, changes, **near)
    return GrainStresses(
        grains,
        polycrystal,
        solved.strain,
        solved.stress,
        strain,
        grains.means(result.stress),
        changes,
        solved.iterations,
    )


# -- the largest -------------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _log_probabilities(
    strains, changes, counts, unit, heat, weights, rows, lowest, step, bins, kernel, out
):
    """``Σ_e n_e ln P_e(s)`` at the levels ``exp(lowest + k step)``, by the histogram of the
    logarithm of the measure of the orientations in each element, spread by the ``kernel``."""
    half = len(kernel) // 2
    n_o = unit.shape[0]
    blocks = 64
    partial = np.zeros((blocks, bins))
    for block in prange(blocks):
        hist = np.empty(bins)
        for e in range(block, len(strains), blocks):
            hist[:] = 0.0
            for o in range(n_o):
                s0 = s1 = s2 = s3 = s4 = s5 = 0.0
                for c in range(6):
                    x = strains[e, c]
                    s0 += unit[o, 0, c] * x
                    s1 += unit[o, 1, c] * x
                    s2 += unit[o, 2, c] * x
                    s3 += unit[o, 3, c] * x
                    s4 += unit[o, 4, c] * x
                    s5 += unit[o, 5, c] * x
                dt = changes[e]
                s0 += heat[o, 0] * dt
                s1 += heat[o, 1] * dt
                s2 += heat[o, 2] * dt
                s3 += heat[o, 3] * dt
                s4 += heat[o, 4] * dt
                s5 += heat[o, 5] * dt
                if rows.shape[1] == 0:
                    value = math.sqrt(
                        0.5 * ((s0 - s1) ** 2 + (s1 - s2) ** 2 + (s2 - s0) ** 2)
                        + 3.0 * (s3 * s3 + s4 * s4 + s5 * s5)
                    )
                else:
                    value = 0.0
                    for r in range(rows.shape[1]):
                        t = (
                            rows[o, r, 0] * s0
                            + rows[o, r, 1] * s1
                            + rows[o, r, 2] * s2
                            + rows[o, r, 3] * s3
                            + rows[o, r, 4] * s4
                            + rows[o, r, 5] * s5
                        )
                        value = max(value, abs(t))
                if value <= 0.0:
                    hist[0] += weights[o]
                    continue
                k = math.ceil((math.log(value) - lowest) / step)
                hist[min(max(k, 0), bins - 1)] += weights[o]
            below = 0.0
            if half == 0:
                for k in range(bins):
                    below += hist[k]
                    partial[block, k] += counts[e] * math.log(max(min(below, 1.0), 1e-300))
            else:
                # P(X exp(z) <= s): the kernel is the cumulative law of z on the grid
                for k in range(bins):
                    p = 0.0
                    for j in range(max(0, k - half), min(bins, k + half + 1)):
                        p += hist[j] * kernel[k - j + half]
                    below = 0.0
                    if k - half > 0:
                        below = 1.0
                    # (the bins farther below than the kernel reaches lie under the level)
                    if below:
                        p += _cumulated(hist, k - half)
                    partial[block, k] += counts[e] * math.log(max(min(p, 1.0), 1e-300))
    for block in range(blocks):
        for k in range(bins):
            out[k] += partial[block, k]


@njit(cache=True, inline="always")
def _cumulated(hist, stop):
    total = 0.0
    for j in range(stop):
        total += hist[j]
    return total


@dataclass(frozen=True)
class LargestGrain:
    """The law of the largest stress of the grains of a part (:func:`largest_grain`): the
    logarithm of its distribution function at ``levels`` of the stress, the number of
    ``grains`` and the ``measure``."""

    levels: np.ndarray
    log_probability: np.ndarray
    grains: float
    measure: str

    def cdf(self, s):
        """The probability that no grain exceeds ``s``."""
        x = np.asarray(s, dtype=float)
        value = np.interp(x, self.levels, self.log_probability, left=-np.inf, right=0.0)
        return np.exp(value)

    def quantile(self, probability=0.5):
        """The stress that no grain exceeds with this ``probability`` (its median by
        default)."""
        p = np.asarray(probability, dtype=float)
        if np.any((p <= 0.0) | (p >= 1.0)):
            raise ValueError("quantile: a probability between 0 and 1")
        f = np.maximum.accumulate(self.log_probability)
        keep = np.concatenate([[True], np.diff(f) > 0.0])
        out = np.interp(np.log(p), f[keep], self.levels[keep])
        return float(out) if out.ndim == 0 else out


def largest_grain(
    result,
    grains,
    *,
    measure: str = "von_mises",
    c_over_a: float | None = None,
    scatter: float = 0.0,
    solids=None,
    orientations: int = 2000,
    seed=0,
) -> LargestGrain:
    """The law of the largest mean stress of the grains of a part from its homogenized analysis
    (see the module): ``grains`` drawn in it (:class:`PartGrains`: the law over their
    orientations, each under the macroscopic strain averaged over it), or their mean diameter
    (a size as in :func:`part_grains`, when there are too many to draw: each under the strain
    of an element, which should not be much smaller than they are). The ``measure`` is
    ``von_mises`` or a family of slip systems (its largest resolved shear stress); ``scatter``
    the relative standard deviation that the neighbours add (:func:`neighbour_scatter`);
    ``orientations`` the number drawn in a uniform texture."""
    from morphogen.homogenization.crystal import slip_systems
    from morphogen.structures.problem import _solid_indices

    mesh = result.mesh
    chosen = _solid_indices(result.problem.cad, solids)
    drawn = isinstance(grains, PartGrains)
    if drawn:
        own = np.unique(grains.overlap.indices)
    elif chosen is None:
        own = np.arange(mesh.n_elements)
    else:
        own = np.flatnonzero(np.isin(mesh.phase, chosen))
    polycrystal = _polycrystal_of(result, set(np.unique(mesh.phase[own]).tolist()))
    if polycrystal.uniform:
        angles = polycrystal.draw(make_rng(seed)[0], int(orientations))
        weights = np.full(len(angles), 1.0 / len(angles))
    else:
        angles, weights = polycrystal.orientations, polycrystal.weights
    strain, changes = result.strains(engineering=True), result.problem.element_changes()
    if drawn:
        counts = np.ones(len(grains))
        strain = grains.means(strain)
        changes = None if changes is None else grains.means(changes)
    else:
        volume = np.abs(tet_volumes(mesh.nodes, mesh.elements))[own]
        counts = _expected(mesh, _nodal_size(result.problem.cad, grains), own, volume)
        strain = strain[own]
        changes = None if changes is None else changes[own]
    # the stress of each orientation under each unit strain, and a unit change of temperature
    unit = np.stack([polycrystal.localize(row, angles).stress for row in np.eye(6)], axis=2)
    heat, dt = np.zeros((len(angles), 6)), np.zeros(len(counts))
    if changes is not None:
        heat, dt = polycrystal.localize(np.zeros(6), angles, 1.0).stress, changes
    if measure == "von_mises":
        rows = np.zeros((len(angles), 0, 6))
    else:
        normals, directions = slip_systems(measure, c_over_a)
        g = euler_to_matrix(angles)
        n = np.einsum("sk,gki->gsi", normals, g)
        m = np.einsum("sk,gki->gsi", directions, g)
        rows = np.stack(
            [
                n[..., 0] * m[..., 0],
                n[..., 1] * m[..., 1],
                n[..., 2] * m[..., 2],
                n[..., 1] * m[..., 2] + n[..., 2] * m[..., 1],
                n[..., 2] * m[..., 0] + n[..., 0] * m[..., 2],
                n[..., 0] * m[..., 1] + n[..., 1] * m[..., 0],
            ],
            axis=2,
        )
    scatter = float(scatter)
    if scatter < 0.0:
        raise ValueError("scatter: the relative standard deviation, >= 0")

    def logs(lowest, step, bins, which):
        half = math.ceil(6.0 * scatter / step) if scatter > 0.0 else 0
        z = np.arange(-half, half + 1) * step
        kernel = (
            np.array([0.5 * (1.0 + math.erf(v / (math.sqrt(2.0) * scatter))) for v in z])
            if half
            else np.ones(1)
        )
        out = np.zeros(bins)
        _log_probabilities(
            np.ascontiguousarray(strain[which]),
            np.ascontiguousarray(dt[which]),
            counts[which],
            np.ascontiguousarray(unit),
            np.ascontiguousarray(heat),
            weights,
            np.ascontiguousarray(rows),
            lowest,
            step,
            bins,
            kernel,
            out,
        )
        return out

    # the bound of the measure in each element, from its norm: where the largest may be
    norm = np.linalg.norm(strain, axis=1)
    gain = np.linalg.norm(unit, axis=(1, 2)).max() * math.sqrt(3.0)
    bound = gain * norm + math.sqrt(3.0) * np.linalg.norm(heat, axis=1).max() * np.abs(dt)
    high = float(bound.max()) * math.exp(6.0 * scatter)
    if not high > 0.0:
        raise ValueError("largest_grain: the part carries no stress")
    # a first pass over a wide range finds the levels where the law rises
    wide_step = math.log(1e4) / (4 * _LEVELS)
    lowest = math.log(high) - math.log(1e4)
    coarse = logs(lowest, wide_step, 4 * _LEVELS + 1, slice(None))
    first = int(np.searchsorted(np.maximum.accumulate(coarse), -60.0))
    last = int(np.searchsorted(np.maximum.accumulate(coarse), -1e-9))
    low = lowest + max(first - 2, 0) * wide_step
    up = lowest + min(last + 2, 4 * _LEVELS) * wide_step
    step = max((up - low) / (_LEVELS - 1), 1e-12)
    keep = bound * math.exp(6.0 * scatter) > math.exp(low)
    fine = logs(low, step, _LEVELS, keep)
    return LargestGrain(np.exp(low + step * np.arange(_LEVELS)), fine, float(counts.sum()), measure)


def neighbour_scatter(
    polycrystal: Polycrystal, stress=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0), *, grains: int = 2000, seed=0
) -> float:
    """The relative standard deviation that the neighbours add to the von Mises stress of the
    grains under a macroscopic ``stress``: over ``grains`` drawn in a periodic cube, the
    logarithm of the stress with its neighbours over that without."""
    rng, _ = make_rng(seed)
    centres = hard_core_points(int(grains), seed=rng)
    tree = cKDTree(centres, boxsize=1.0)
    owner = tree.query(rng.random((100 * grains, 3)), workers=settings.workers())[1]
    volumes = np.maximum(np.bincount(owner, minlength=grains), 1) / (100.0 * grains)
    angles = polycrystal.draw(rng, int(grains))
    strain = np.linalg.solve(polycrystal.stiffness, np.asarray(stress, dtype=float))
    alone = von_mises(polycrystal.localize(strain, angles).stress)
    near = von_mises(
        polycrystal.localize(strain, angles, centres=centres, volumes=volumes, period=1.0).stress
    )
    return float(np.log(near / alone).std())
