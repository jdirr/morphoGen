"""A deformed cell filled with a new material, and loaded again (theory notes, §432): the
skeleton of an interpenetrating composite folded before its pores are filled, a foam
crushed and then injected, a lattice shaped and then cast.

:class:`DeformedCell` is a monitor of a loading path in finite strains: it keeps the last
state of the cell. :meth:`DeformedCell.filled` then takes the deformed cell as a new
reference configuration: its pores are the new material, meshed with the solid
(:class:`FilledCell`), which starts free of stress, while the solid goes on from its own
history (:class:`Start`): its stresses, its hardening, its memory of the shape that it
had::

    folded = DeformedCell()
    cell.run({"times": [0, 10, 11], "strain": {"33": [0, -0.4, None]}}, monitor=folded)
    both = folded.filled(size=0.2)
    composite = NonlinearFEProblem(both.mesh, {1: polymer, 0: rubber}, "periodic",
                                   kinematics="finite", integration="bbar", start=both.start)
    composite.run({"times": [0, 1], "strain": {"33": -0.3}})

*The solid.* A point of the solid whose gradient was ``F0`` when the cell was filled has
the gradient ``F F0`` under a gradient ``F`` of the filled cell. Its law is evaluated
there, with the internal variables that it had, and its nominal stress brought to the new
reference, ``P' = P(F F0) F0^T / J0``. The new mesh is not the old one: each of its points
in the solid takes the gradient and the internal variables of the nearest point of the old
mesh, in the deformed cell. The stresses carried over are in equilibrium up to the error
of this transfer, which the first step of the new path relaxes.

*The geometry.* The deformed solid is an image: the voxels whose centre is in one of its
deformed elements. The level set of the new mesh is the distance to the faces of that
image, smoothed over a voxel, at the level that gives the solid its own deformed volume.
Walls closer to each other than about two voxels are joined, and the new material does not
go between them; a hole smaller than that is closed. Elements much larger than the
thickness of a wall leave holes through it, by which the pores of its two sides join: a
warning tells it."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from morphogen.homogenization import finite as fin

log = logging.getLogger("morphogen")

#: The phases of a filled cell: the solid that was deformed, and the new material
SOLID, FILLER = 1, 0
#: The eight tetrahedra of a 10-node one, by the numbers of its nodes: the faces of the
#: deformed element are those of its corners and mid-edge nodes
_EIGHT = ((0, 4, 6, 7), (4, 1, 5, 8), (6, 5, 2, 9), (7, 8, 9, 3), (4, 5, 6, 8), (4, 6, 7, 8),
          (5, 6, 8, 9), (6, 7, 8, 9))  # fmt: skip
#: The width of the smoothing of the distances to the faces of the image, in voxels
_SMOOTH = 0.7
#: The share of the volume of the pores below which a part of them is not counted
_PART = 0.01
#: The share of the voxels of the solid that are in two of its elements above which it is
#: told: the solid overlaps itself, its walls gone through each other
_OVERLAP = 0.03


@dataclass(frozen=True)
class Start:
    """The state from which the points of a cell start a path in finite strains (the option
    ``start`` of :class:`~morphogen.homogenization.nonlinear.NonlinearFEProblem`):
    ``gradients``, ``F0 - I`` of each integration point (points x 9, rows of ``F0`` one
    after the other) when the cell became the reference configuration; ``state``, its
    internal variables; ``carried``, whether it has a history at all (the points without
    one are at rest: a new material); ``stress``, the macroscopic Cauchy stress of the
    cell at that time (6), from which the stresses prescribed by the path start."""

    gradients: np.ndarray = field(repr=False)
    state: np.ndarray = field(repr=False)
    carried: np.ndarray = field(repr=False)
    stress: np.ndarray

    def __post_init__(self) -> None:
        n = np.asarray(self.carried).size
        if np.shape(self.gradients) != (n, 9) or np.shape(self.state)[:1] != (n,):
            raise ValueError("start: a gradient (9) and internal variables for each point")
        f0 = np.asarray(self.gradients).reshape(-1, 3, 3) + np.eye(3)
        if np.any(np.linalg.det(f0) <= 0):
            raise ValueError("start: gradients of positive determinants")

    def total(self, grads) -> np.ndarray:
        """``F F0 - I``: the gradients of the laws for the gradients ``F - I``."""
        out = np.empty_like(grads)
        _compose(grads, self.gradients, out)
        return out

    def pull(self, stress, tangent) -> None:
        """The nominal stresses of the laws and their tangents brought to the reference
        configuration of the cell, in place."""
        _pull(stress, tangent, self.gradients, self.carried)

    def variables(self, width: int) -> np.ndarray:
        """The internal variables in arrays of a given width."""
        state = np.asarray(self.state, dtype=float)
        if state.shape[1] > width and np.any(state[:, width:]):
            raise ValueError(
                "start: the behaviours of the points have fewer internal variables than those "
                "of their history: give the solid the material that it was deformed with"
            )
        out = np.zeros((len(state), width))
        kept = min(width, state.shape[1])
        out[:, :kept] = state[:, :kept]
        return out


@njit(cache=True)
def _compose(grads, base, out):
    """``(I + H)(I + H0) - I = H + H0 + H H0`` at each point."""
    for p in range(grads.shape[0]):
        for i in range(3):
            for j in range(3):
                s = grads[p, 3 * i + j] + base[p, 3 * i + j]
                for k in range(3):
                    s += grads[p, 3 * i + k] * base[p, 3 * k + j]
                out[p, 3 * i + j] = s


@njit(cache=True)
def _pull(stress, tangent, base, carried):
    """``P F0^T / J0`` and its tangent ``A_iMjN F0_KM F0_LN / J0``, in place."""
    f = np.empty((3, 3))
    row = np.empty((9, 9))
    for p in range(stress.shape[0]):
        if not carried[p]:
            continue
        for k in range(9):
            f[k // 3, k % 3] = base[p, k] + (1.0 if k % 4 == 0 else 0.0)
        det = (
            f[0, 0] * (f[1, 1] * f[2, 2] - f[1, 2] * f[2, 1])
            - f[0, 1] * (f[1, 0] * f[2, 2] - f[1, 2] * f[2, 0])
            + f[0, 2] * (f[1, 0] * f[2, 1] - f[1, 1] * f[2, 0])
        )
        for i in range(3):
            a, b, c = stress[p, 3 * i], stress[p, 3 * i + 1], stress[p, 3 * i + 2]
            for k in range(3):
                stress[p, 3 * i + k] = (a * f[k, 0] + b * f[k, 1] + c * f[k, 2]) / det
        for i in range(3):  # the first index, then the second
            for k in range(3):
                for c in range(9):
                    row[3 * i + k, c] = (
                        tangent[p, 3 * i, c] * f[k, 0]
                        + tangent[p, 3 * i + 1, c] * f[k, 1]
                        + tangent[p, 3 * i + 2, c] * f[k, 2]
                    )
        for r in range(9):
            for j in range(3):
                for k in range(3):
                    tangent[p, r, 3 * j + k] = (
                        row[r, 3 * j] * f[k, 0]
                        + row[r, 3 * j + 1] * f[k, 1]
                        + row[r, 3 * j + 2] * f[k, 2]
                    ) / det


@njit(cache=True)
def _paint(tets, steps, wrap, image, inside):
    """The voxels whose centre is in one of the tetrahedra (n x 4 x 3, in the box whose
    lower corner is the origin) marked in ``image``, and ``inside`` the number of those
    that have it strictly inside; through the faces of the box where ``wrap``."""
    shape = image.shape
    lo = np.empty(3, dtype=np.int64)
    hi = np.empty(3, dtype=np.int64)
    m = np.empty((3, 3))
    x = np.empty(3)
    for t in range(tets.shape[0]):
        p = tets[t]
        for d in range(3):
            least = min(p[0, d], p[1, d], p[2, d], p[3, d])
            most = max(p[0, d], p[1, d], p[2, d], p[3, d])
            lo[d] = int(np.ceil(least / steps[d] - 0.5 - 1e-9))
            hi[d] = int(np.floor(most / steps[d] - 0.5 + 1e-9))
            if not wrap:
                lo[d] = max(lo[d], 0)
                hi[d] = min(hi[d], shape[d] - 1)
        a, b, c = p[1] - p[0], p[2] - p[0], p[3] - p[0]
        det = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        if det == 0.0:
            continue
        for d in range(3):  # the rows of the inverse: the barycentric coordinates
            e, g = (d + 1) % 3, (d + 2) % 3
            m[0, d] = (b[e] * c[g] - b[g] * c[e]) / det
            m[1, d] = (c[e] * a[g] - c[g] * a[e]) / det
            m[2, d] = (a[e] * b[g] - a[g] * b[e]) / det
        for i in range(lo[0], hi[0] + 1):
            x[0] = (i + 0.5) * steps[0] - p[0, 0]
            for j in range(lo[1], hi[1] + 1):
                x[1] = (j + 0.5) * steps[1] - p[0, 1]
                for k in range(lo[2], hi[2] + 1):
                    x[2] = (k + 0.5) * steps[2] - p[0, 2]
                    u = m[0, 0] * x[0] + m[0, 1] * x[1] + m[0, 2] * x[2]
                    v = m[1, 0] * x[0] + m[1, 1] * x[1] + m[1, 2] * x[2]
                    w = m[2, 0] * x[0] + m[2, 1] * x[1] + m[2, 2] * x[2]
                    least = min(u, v, w, 1.0 - u - v - w)
                    if least >= -1e-9:
                        at = i % shape[0], j % shape[1], k % shape[2]
                        image[at] = True
                        if least > 1e-9:
                            inside[at] += 1


def _point_positions(nodes, elements, order: int) -> np.ndarray:
    """The positions of the integration points of a mesh (points x 3)."""
    from morphogen.homogenization.fe import GAUSS

    gp, _ = GAUSS[order]
    corner = np.column_stack([1.0 - gp.sum(axis=1), gp]) if gp.shape[1] == 3 else gp
    if order == 1:
        shape = corner
    else:
        pairs = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
        shape = np.column_stack(
            [corner * (2.0 * corner - 1.0)] + [4.0 * corner[:, a] * corner[:, b] for a, b in pairs]
        )
    return np.einsum("qa,eai->eqi", shape, nodes[elements]).reshape(-1, 3)


def _pores_of_image(solid) -> int:
    """The number of parts of the pores of an image (voxels joined by their faces, not
    through those of the box)."""
    from scipy import ndimage

    labels, _ = ndimage.label(~solid)
    counts = np.bincount(labels.ravel())[1:]
    return int(np.count_nonzero(counts > _PART * counts.sum()))


def _pores_of_mesh(mesh) -> int:
    """The number of parts of the new material in a mesh (elements joined by a node)."""
    from morphogen.mesh.tetra import TetMesh

    new = np.asarray(mesh.phase) != SOLID
    nodes, elements = np.unique(np.asarray(mesh.elements)[new, :4], return_inverse=True)
    part = TetMesh(np.asarray(mesh.nodes)[nodes], elements.reshape(-1, 4),
                   np.zeros(int(new.sum()), dtype=np.int64), mesh.lower, mesh.upper)  # fmt: skip
    labels, n = part.components()
    volumes = np.bincount(labels, weights=np.abs(part.volumes()), minlength=n)
    return int(np.count_nonzero(volumes > _PART * volumes.sum()))


@dataclass
class FilledCell:
    """A deformed cell and the material that fills its pores (:meth:`DeformedCell.filled`):
    the ``mesh`` of both (phase 1: the solid, phase 0: the new material) in the box of the
    deformed cell, the ``start`` of the solid's points, and the volume ``fraction`` of the
    solid in the mesh; ``deformed_fraction``: that of the deformed elements."""

    mesh: object = field(repr=False)
    start: Start | None = field(repr=False)
    fraction: float
    deformed_fraction: float


class DeformedCell:
    """The state of a cell at the end of a loading path in finite strains by finite
    elements (or at its last step up to ``time``), kept as the monitor of the path
    (``run(path, monitor=DeformedCell())``), to be filled (:meth:`filled`).

    ``mesh``: that of the path; ``strain``: the macroscopic one (the components of ``F -
    I``); ``displacement`` of the nodes (nodes x 3); ``gradients``, ``state`` and
    ``weights`` of the integration points; ``stress``: the macroscopic Cauchy stress;
    ``temperature``: the change of temperature."""

    def __init__(self, time: float | None = None):
        self.until = None if time is None else float(time)
        self.time = None
        self.mesh = None

    def __call__(self, step) -> bool:
        if self.until is not None and step.time > self.until + 1e-9 * max(1.0, abs(self.until)):
            return False
        disc = step.disc
        problem = getattr(disc, "problem", None)
        if not getattr(disc, "finite", False) or not hasattr(disc, "displacement") or (
            getattr(disc, "mesh", None) is None
        ):  # fmt: skip
            raise ValueError("DeformedCell: the paths in finite strains of finite element problems")
        if problem.behaviours.crystals:
            raise ValueError("DeformedCell: not with crystals (the lattices of their points)")
        if getattr(problem, "start", None) is not None:
            raise ValueError("DeformedCell: a cell filled once is not filled again")
        self.time, self.mesh, self.bc = float(step.time), disc.mesh, problem.bc
        self.strain = np.array(step.strain, dtype=float)
        self.displacement = np.array(disc.displacement(step.q, step.strain)).reshape(-1, 3)
        self.gradients, self.weights = step.grads.copy(), step.wts.copy()
        self.state, self.temperature = step.state.copy(), float(step.temperature)
        full = np.einsum("i,ij->j", step.wts, step.sigma) / problem.box_volume
        full = full + problem._extra_stress()
        self.stress = np.asarray(fin.cauchy(full, fin.gradient_of(self.strain)), dtype=float)
        return False

    @property
    def box(self) -> np.ndarray:
        """The sides of the deformed cell."""
        self._kept()
        return np.asarray(self.mesh.size, dtype=float) * (1.0 + self.strain[:3])

    @property
    def fraction(self) -> float:
        """The volume fraction of the solid in the deformed cell."""
        f = self.gradients.reshape(-1, 3, 3) + np.eye(3)
        return float(np.dot(self.weights, np.linalg.det(f)) / np.prod(self.box))

    def _kept(self) -> None:
        if self.mesh is None:
            raise ValueError("DeformedCell: give it to a path first, run(path, monitor=...)")
        if np.any(np.abs(self.strain[3:]) > 1e-9):
            raise ValueError("DeformedCell: a cell sheared is no box: give it zero shear strains")

    def _deformed(self, points) -> np.ndarray:
        """Positions of points of the deformed cell from the lower corner of its box."""
        return points - np.asarray(self.mesh.lower) * (1.0 + self.strain[:3])

    def image(self, resolution: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """The deformed solid as an image: the voxels whose centre is in a deformed element
        (booleans), ``resolution`` of them along the longest side of the box, and their
        sizes."""
        solid, _, steps = self._painted(resolution)
        return solid, steps

    def _painted(self, resolution: int) -> tuple[np.ndarray, float, np.ndarray]:
        """The image of the solid, the share of its voxels that are in two elements, and
        the sizes of the voxels."""
        self._kept()
        phases = np.unique(self.mesh.phase)
        if phases.size > 1:
            raise ValueError(
                f"DeformedCell: a skeleton of one solid can be filled, not of the phases "
                f"{phases.tolist()}"
            )
        if resolution < 8:
            raise ValueError("resolution: at least 8 voxels along the longest side")
        box = self.box
        shape = np.maximum(np.rint(resolution * box / box.max()).astype(int), 4)
        steps = box / shape
        x = self._deformed(np.asarray(self.mesh.nodes) + self.displacement)
        elements = np.asarray(self.mesh.elements)
        if self.mesh.order == 2:
            elements = np.concatenate([elements[:, list(s)] for s in _EIGHT])
        out = np.zeros(tuple(shape), dtype=np.bool_)
        inside = np.zeros(tuple(shape), dtype=np.int64)
        _paint(x[elements], steps, self.bc == "periodic", out, inside)
        return out, float(np.count_nonzero(inside > 1) / max(np.count_nonzero(out), 1)), steps

    def level_set(self, resolution: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """The function of the new mesh at the voxels of :meth:`image`, positive in the
        solid, and their sizes."""
        from scipy import ndimage
        from scipy.optimize import brentq

        solid, twice, steps = self._painted(resolution)
        exact = self.fraction
        if solid.all() or not solid.any():
            raise ValueError("DeformedCell: no pore, or no solid, at this resolution")
        if twice > _OVERLAP:
            log.warning(
                "deformed cell: its elements overlap over %.1f %% of the volume of the solid: "
                "walls gone through each other (the path of a ContactCell stops them)",
                100.0 * twice,
            )
        width = 8
        wide = np.pad(solid, width, mode="wrap" if self.bc == "periodic" else "symmetric")
        half = 0.5 * float(steps.min())  # (to the faces of the voxels, not to their centres)
        distance = np.where(
            wide,
            ndimage.distance_transform_edt(wide, sampling=steps) - half,
            half - ndimage.distance_transform_edt(~wide, sampling=steps),
        )
        smooth = ndimage.gaussian_filter(distance, _SMOOTH)
        smooth = smooth[tuple(slice(width, -width) for _ in range(3))]

        def excess(level: float) -> float:
            """The solid above a level, more than its own volume: the share of each voxel
            from its distance to the interface (the voxels of a flat wall are all at the
            same distance, and their count would jump by a layer)."""
            share = (smooth - level) / (2.0 * half) + 0.5
            return float(np.clip(share, 0.0, 1.0).mean()) - exact

        low, high = -2.0 * half, 2.0 * half  # (no further than a voxel)
        if excess(low) <= 0.0:
            level = low
        elif excess(high) >= 0.0:
            level = high
        else:
            level = float(brentq(excess, low, high, xtol=1e-6 * half))
        return smooth - level, steps

    def filled(self, size: float, *, resolution: int = 64, history: bool = True,
               order: int = 2, **options) -> FilledCell:  # fmt: skip
        """The deformed cell with its pores filled by a new material: a mesh of both, of
        elements up to ``size`` and, by default, no smaller than a voxel, whose interface
        is that of the deformed solid seen at ``resolution`` voxels along the longest side
        of its box; with ``history``, the state of the solid carried over (:class:`Start`),
        otherwise a solid at rest in its new shape (annealed). ``order`` and the other
        ``options``: those of
        :func:`~morphogen.mesh.conforming.conforming_mesh`."""
        from scipy.spatial import cKDTree

        from morphogen.domain import Domain
        from morphogen.image import VoxelImage
        from morphogen.mesh.conforming import conforming_mesh
        from morphogen.models.image import ImageStructure

        self._kept()
        if history and self.temperature != 0.0:
            raise ValueError(
                "DeformedCell: the temperature of the solid has changed by "
                f"{self.temperature:g} when the cell is filled: end its path at the reference "
                "temperature, or fill it without its history"
            )
        level, steps = self.level_set(resolution)
        periodic = self.bc == "periodic"
        box = self.box
        micro = ImageStructure(
            Domain(tuple(box), periodic=periodic),
            VoxelImage(level, spacing=tuple(steps)),
            ("grey", level, (0.0,)),
            np.zeros(3),
        )
        options.setdefault("curved", False)
        # (the interface is not known below a voxel: no element is smaller, by default)
        options.setdefault("min_size", min(max(0.1 * size, float(steps.max())), 0.5 * size))
        mesh = conforming_mesh(micro, size=size, phases="all", order=order, **options)
        solid = np.asarray(mesh.phase) == SOLID
        volumes = np.abs(mesh.volumes())
        fraction = float(volumes[solid].sum() / volumes.sum())
        apart, joined = _pores_of_image(self.image(resolution)[0]), _pores_of_mesh(mesh)
        if joined < apart:
            log.warning(
                "filled cell: the new material is in %d part(s) in the mesh and the pores in "
                "%d in the deformed cell: holes through its walls, which the elements are too "
                "large for (a smaller size, or hausdorff=...)",
                joined,
                apart,
            )
        start = None
        if history:
            old = self._deformed(np.asarray(self.mesh.nodes) + self.displacement)
            old = _point_positions(old, np.asarray(self.mesh.elements), self.mesh.order)
            new = np.asarray(mesh.nodes, dtype=float) - np.asarray(mesh.lower)
            new = _point_positions(new, np.asarray(mesh.elements), mesh.order)
            if periodic:  # (in [0, box): the tree of a torus)
                old, new = (np.minimum(np.mod(x, box), box * (1.0 - 1e-12)) for x in (old, new))
            carried = np.repeat(solid, len(new) // len(solid))
            _, nearest = cKDTree(old, boxsize=box if periodic else None).query(new[carried])
            gradients = np.zeros((len(new), 9))
            state = np.zeros((len(new), self.state.shape[1]))
            gradients[carried], state[carried] = self.gradients[nearest], self.state[nearest]
            start = Start(gradients, state, carried, self.stress.copy())
        return FilledCell(mesh, start, fraction, self.fraction)


__all__ = ["DeformedCell", "FilledCell", "Start"]
