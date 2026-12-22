"""Synthetic images of structures, in their reference configuration or deformed: the grey
levels of the phases averaged over each voxel, blurred by the point spread function and
recorded.

**Structures.** A realization of any model (its phases at any point, through their
implicit functions), a voxel image of phases (a segmented scan: the phase of the nearest
voxel), or fluorescent beads (:class:`Beads`: point sources).

**Partial volumes.** The intensity of a voxel is the mean of the grey levels of the phases
over it (Tong et al. 2026 write them as fractions of the full scale). In the deformed
configuration a point ``x`` takes the phase of the structure at ``X = φ^{-1}(x)``
(:mod:`morphogen.imaging.deformations`): the deformed geometry is exact. The mean is that of
``s^3`` points per voxel (``supersampling``), at the centres of its sub-voxels; a voxel
whose centre maps back deeper in a phase than the half diagonal of the voxel, enlarged by
the inverse map, lies wholly in that phase (its implicit function is Lipschitz) and takes
its level without sub-samples.

**Blur.** The voxel means are convolved with the Gaussian point spread function, computed
on a grid extended by ``4 σ`` beyond the image so that its faces see the structure beyond
them, then cut back. The convolution of the voxel means stands for the mean over each voxel
of the blurred structure: equal for blurs wide against a voxel, within the error of the
partial volumes otherwise.

**Beads** (:class:`Beads`). Fluorescent particles smaller than the resolution are point
sources: each adds the Gaussian of the point spread function, integrated over each voxel,
``Π_i [Φ((b_i - c_i) / σ_i) - Φ((a_i - c_i) / σ_i)]`` for the voxel ``[a, b]`` and the
centre ``c`` (cut five standard deviations away), scaled so that a bead at the centre of a
voxel gives that voxel its ``brightness``. Deformed, each bead moves with the medium, ``c =
X + u(X)``, and keeps its image (the particles do not deform). Their centres are drawn at
a minimum distance from each other (:func:`bead_centres`, random sequential addition), as
Poisson-disc sampling does in the synthetic volumes of Tong et al. (2026).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, special

from morphogen._jit import njit
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.imaging.optics import Acquisition, PointSpread

#: Points of the structure queried at once
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Imaging:
    """How a structure is imaged: the grey ``levels`` of its phases (fractions of the full
    scale), the point spread function ``psf`` (None: none), the ``acquisition`` (bits,
    noise) and the ``supersampling`` of the partial volumes (``s^3`` points per voxel)."""

    levels: dict = field(default_factory=lambda: {0: 0.2, 1: 0.8})
    psf: PointSpread | None = None
    acquisition: Acquisition = field(default_factory=Acquisition)
    supersampling: int = 3

    def __post_init__(self) -> None:
        levels = {int(k): float(v) for k, v in dict(self.levels).items()}
        if not levels:
            raise ValueError("levels: the grey level of each phase")
        object.__setattr__(self, "levels", levels)
        if self.psf is not None and not isinstance(self.psf, PointSpread):
            object.__setattr__(self, "psf", PointSpread(self.psf))
        if int(self.supersampling) < 1:
            raise ValueError("supersampling: at least 1")
        object.__setattr__(self, "supersampling", int(self.supersampling))

    def to_dict(self) -> dict:
        return {
            "levels": {str(k): v for k, v in self.levels.items()},
            "psf": None if self.psf is None else self.psf.to_dict(),
            "acquisition": self.acquisition.to_dict(),
            "supersampling": self.supersampling,
        }


@dataclass(frozen=True, eq=False)
class Beads:
    """Fluorescent beads: their ``centres`` (n x 3, in the reference configuration), the
    ``brightness`` of a bead at the centre of a voxel and the ``background`` (fractions of
    the full scale), in a ``domain``."""

    centres: np.ndarray
    domain: Domain
    brightness: float = 0.8
    background: float = 0.0

    def __post_init__(self) -> None:
        c = np.asarray(self.centres, dtype=float).reshape(-1, 3)
        object.__setattr__(self, "centres", c)

    @property
    def count(self) -> int:
        return len(self.centres)


def bead_centres(
    domain: Domain,
    *,
    count: int | None = None,
    density: float | None = None,
    min_distance: float = 0.0,
    seed=None,
    max_trials: int = 200,
) -> np.ndarray:
    """Centres of beads uniform in the box of ``domain``, ``count`` of them or ``density``
    per unit volume, at least ``min_distance`` apart (random sequential addition; periodic
    distances in a periodic domain). Raises when the box cannot hold them."""
    from scipy.spatial import cKDTree

    if (count is None) == (density is None):
        raise ValueError("give exactly one of 'count' and 'density'")
    n = int(count) if count is not None else round(float(density) * domain.volume)
    rng = np.random.default_rng(seed)
    lower, lengths = domain.lower, domain.lengths
    if n <= 0:
        return np.zeros((0, 3))
    d = float(min_distance)
    if d <= 0.0:
        return lower + rng.random((n, 3)) * lengths
    fraction = n * math.pi * d**3 / 6.0 / domain.volume
    if fraction > 0.25:
        raise ValueError(
            f"min_distance: {n} beads {d} apart fill {fraction:.2f} of the box; "
            "at most 0.25 (random sequential addition jams near 0.38)"
        )
    box = lengths if domain.periodic else None
    kept = np.zeros((0, 3))
    for _ in range(int(max_trials)):
        need = n - len(kept)
        if need <= 0:
            break
        trial = rng.random((max(2 * need, 4096), 3)) * lengths
        # against the beads kept, then among the trials in order
        if len(kept):
            tree = cKDTree(kept - lower, boxsize=box)
            far = np.isinf(tree.query(trial, k=1, distance_upper_bound=d)[0])
            trial = trial[far]
        if not len(trial):
            continue
        pairs = cKDTree(trial, boxsize=box).query_pairs(d, output_type="ndarray")
        bad = np.zeros(len(trial), dtype=bool)
        for i, j in pairs[np.argsort(pairs[:, 1])] if len(pairs) else ():
            if not bad[i]:
                bad[j] = True
        trial = trial[~bad][:need]
        kept = np.concatenate([kept, trial + lower])
    if len(kept) < n:
        raise ValueError(
            f"min_distance: placed {len(kept)} of {n} beads; lower the density or the distance"
        )
    return kept[:n]


# -- the grid of an image and its extension ---------------------------------------------


def image_grid(structure, *, shape=None, voxel_size=None, grid: Grid | None = None) -> Grid:
    """The grid of the images of a structure: a ``grid``, or the box of the structure cut
    into ``shape`` voxels or voxels of ``voxel_size``."""
    if grid is not None:
        return grid
    domain = structure.domain if not isinstance(structure, VoxelImage) else structure.domain()
    return Grid.for_domain(domain, shape=shape, voxel_size=voxel_size)


def _margin(psf: PointSpread | None, spacing) -> np.ndarray:
    if psf is None:
        return np.zeros(3, dtype=int)
    return np.ceil(4.0 * psf.in_voxels(spacing)).astype(int)


def _centres(origin, spacing, shape, k0: int, k1: int) -> np.ndarray:
    axes = [origin[a] + (np.arange(shape[a]) + 0.5) * spacing[a] for a in range(2)]
    z = origin[2] + (np.arange(k0, k1) + 0.5) * spacing[2]
    gx, gy, gz = np.meshgrid(axes[0], axes[1], z, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)


# -- the phases of structures at points ------------------------------------------------


class _Phases:
    """The phases of a structure at points, and their implicit functions where it has
    them."""

    def __init__(self, structure):
        self.structure = structure
        self.image = structure if isinstance(structure, VoxelImage) else None
        self.functions = False
        if self.image is None:
            from morphogen.models.implicit import point_functions

            self.functions = point_functions(structure)
            self.lipschitz = float(getattr(structure, "lipschitz", 1.0) or 1.0)

    def at(self, points) -> np.ndarray:
        if self.image is not None:
            return _nearest_voxel(self.image, points)
        if self.functions:
            from morphogen.morphology.measures import phases_at

            return np.asarray(phases_at(self.structure, points), dtype=np.int64)
        from morphogen.rve.spherical import phases_at

        return phases_at(self.structure, points)

    def deepest(self, points, reach: float):
        """The phase of the smallest function at each point and how deep in it the point
        lies (the opposite of that function, clipped to ``reach``)."""
        from morphogen.models.implicit import functions_at

        micro = self.structure
        pts = micro.domain.wrap(points) if micro.domain.periodic else points
        values = functions_at(micro, pts, reach)
        keys = sorted(values)
        stack = np.stack([np.clip(np.asarray(values[k], float), -reach, reach) for k in keys])
        best = np.argmin(stack, axis=0)
        return np.asarray(keys)[best], -stack[best, np.arange(stack.shape[1])]


def _nearest_voxel(image: VoxelImage, points) -> np.ndarray:
    rel = (np.asarray(points, float) - np.asarray(image.origin)) / np.asarray(image.spacing)
    idx = np.floor(rel).astype(np.int64)
    shape = np.asarray(image.shape)
    idx = np.mod(idx, shape) if image.periodic else np.clip(idx, 0, shape - 1)
    return np.asarray(image.data)[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.int64)


def _levels_of(phases: np.ndarray, levels: dict) -> np.ndarray:
    if not phases.size:
        return np.zeros(0)
    keys = np.unique(phases)
    missing = [int(k) for k in keys if int(k) not in levels]
    if missing:
        raise ValueError(
            f"levels: no grey level for the phases {missing} (give one for each "
            f"phase of the structure)"
        )
    table = np.zeros(int(keys.max()) + 1)
    for k, v in levels.items():
        if 0 <= k < len(table):
            table[k] = v
    return table[phases]


def _check_levels(structure, levels: dict) -> None:
    """Every phase of the structure has its grey level."""
    if isinstance(structure, VoxelImage):
        phases = [int(k) for k in np.unique(np.asarray(structure.data))]
    else:
        try:
            phases = list(structure.implicit_phases())
        except (AttributeError, NotImplementedError):
            return
    missing = [k for k in phases if k not in levels]
    if missing:
        raise ValueError(
            f"levels: no grey level for the phases {missing} (give one for each "
            f"phase of the structure, {phases})"
        )


def _stretch_bound(deformation, points) -> np.ndarray:
    """A bound of how much the inverse map lengthens a small segment at each point,
    ``1 / σ_min(I + ∇u)``."""
    if deformation is None:
        return np.ones(len(points))
    jac = deformation.gradient(points) + np.eye(3)
    smallest = np.linalg.svd(jac, compute_uv=False)[:, -1]
    return 1.0 / np.maximum(smallest, 1e-12)


def _object(phases: _Phases, deformation, origin, spacing, shape, imaging: Imaging) -> np.ndarray:
    """The grey levels of the phases averaged over the voxels of a grid (partial volumes),
    in the configuration that ``deformation`` gives (None: the reference)."""
    s = imaging.supersampling
    spacing = np.asarray(spacing, float)
    out = np.empty(tuple(int(n) for n in shape))
    offsets = (
        np.stack(np.meshgrid(*[np.arange(s)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5
    ) / s - 0.5
    offsets = offsets * spacing
    half_diagonal = 0.5 * float(np.linalg.norm(spacing))
    slab = max(1, _CHUNK // max(1, shape[0] * shape[1]))
    for k0 in range(0, shape[2], slab):
        k1 = min(shape[2], k0 + slab)
        x = _centres(origin, spacing, shape, k0, k1)
        X = x if deformation is None else deformation.inverse(x)
        values = np.empty(len(x))
        mixed = np.ones(len(x), dtype=bool)
        if phases.functions and s > 1:
            reach = 3.0 * half_diagonal * phases.lipschitz
            radius = 1.5 * half_diagonal * phases.lipschitz * _stretch_bound(deformation, X)
            phase, depth = phases.deepest(X, max(reach, float(radius.max())))
            pure = depth > radius
            values[pure] = _levels_of(phase[pure], imaging.levels)
            mixed = ~pure
        idx = np.flatnonzero(mixed)
        step = max(1, _CHUNK // len(offsets))
        for a in range(0, len(idx), step):
            sel = idx[a : a + step]
            sub = (x[sel][:, None, :] + offsets[None]).reshape(-1, 3)
            subX = sub if deformation is None else deformation.inverse(sub)
            grey = _levels_of(phases.at(subX), imaging.levels)
            values[sel] = grey.reshape(len(sel), len(offsets)).mean(axis=1)
        out[:, :, k0:k1] = values.reshape(shape[0], shape[1], k1 - k0)
    return out


@njit(cache=True)
def _splat(image, lower, factors_x, factors_y, factors_z, scale, periodic):
    nx, ny, nz = image.shape
    w = factors_x.shape[1]
    for b in range(lower.shape[0]):
        for a in range(w):
            i = lower[b, 0] + a
            if periodic:
                i %= nx
            elif i < 0 or i >= nx:
                continue
            fx = factors_x[b, a] * scale[b]
            for c in range(factors_y.shape[1]):
                j = lower[b, 1] + c
                if periodic:
                    j %= ny
                elif j < 0 or j >= ny:
                    continue
                fxy = fx * factors_y[b, c]
                for d in range(factors_z.shape[1]):
                    k = lower[b, 2] + d
                    if periodic:
                        k %= nz
                    elif k < 0 or k >= nz:
                        continue
                    image[i, j, k] += fxy * factors_z[b, d]


def _periodic_copies(beads: Beads, deformation, reach) -> np.ndarray:
    """The centres of beads and of their periodic images near the faces of their box, as
    far as the displacements and the blur reach."""
    domain = beads.domain
    lower, lengths = domain.lower, domain.lengths
    move = 0.0
    if deformation is not None:
        probe = (
            np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)
            * lengths
            + lower
        )
        move = float(np.abs(deformation.displacement(probe)).max())
    centres = beads.centres
    for a in range(3):
        width = min(lengths[a], move + float(reach[a]))
        low = centres[centres[:, a] < lower[a] + width].copy()
        high = centres[centres[:, a] > lower[a] + lengths[a] - width].copy()
        low[:, a] += lengths[a]
        high[:, a] -= lengths[a]
        centres = np.concatenate([centres, low, high])
    return centres


def _bead_image(beads: Beads, deformation, origin, spacing, shape, psf: PointSpread) -> np.ndarray:
    """The image of beads (fractions of the full scale) on a grid."""
    spacing = np.asarray(spacing, float)
    sigma = psf.in_voxels(spacing)
    if np.any(sigma <= 0.0):
        raise ValueError("beads: a point spread function of positive widths")
    half = np.ceil(5.0 * sigma).astype(int) + 1  # the Gaussian cut at five deviations
    reference = beads.centres
    if beads.domain.periodic and len(reference):
        reference = _periodic_copies(beads, deformation, half * spacing)
    centres = reference if deformation is None else deformation.deform(reference)
    pos = (centres - np.asarray(origin)) / spacing  # in voxels, voxel i spanning [i, i + 1]
    width = 2 * half + 1
    lower = np.floor(pos).astype(np.int64) - half
    factors = []
    for a in range(3):
        edges = lower[:, a, None] + np.arange(width[a] + 1)[None, :]
        cdf = special.ndtr((edges - pos[:, a, None]) / sigma[a])
        factors.append(np.ascontiguousarray(np.diff(cdf, axis=1)))
    peak = np.prod([special.erf(0.5 / (math.sqrt(2.0) * s)) for s in sigma])
    image = np.full(tuple(int(n) for n in shape), float(beads.background))
    scale = np.full(len(pos), float(beads.brightness) / peak)
    _splat(image, lower, factors[0], factors[1], factors[2], scale, False)
    return image


def render(
    structure,
    *,
    imaging: Imaging | None = None,
    deformation=None,
    shape=None,
    voxel_size=None,
    grid: Grid | None = None,
) -> VoxelImage:
    """The intensity of the image of a structure (fractions of the full scale, before the
    recording): a realization, a voxel image of phases or :class:`Beads`, in its reference
    configuration or deformed by ``deformation``; on ``grid``, or the box of the
    structure cut into ``shape`` voxels (or voxels of ``voxel_size``)."""
    imaging = Imaging() if imaging is None else imaging
    grid = image_grid(structure, shape=shape, voxel_size=voxel_size, grid=grid)
    spacing = np.asarray(grid.spacing, float)
    shape = np.asarray(grid.shape)
    if isinstance(structure, Beads):
        if imaging.psf is None:
            raise ValueError("beads: give the point spread function of the imaging")
        data = _bead_image(structure, deformation, grid.origin, spacing, shape, imaging.psf)
    else:
        _check_levels(structure, imaging.levels)
        margin = _margin(imaging.psf, spacing)
        origin = np.asarray(grid.origin, float) - margin * spacing
        data = _object(
            _Phases(structure), deformation, origin, spacing, shape + 2 * margin, imaging
        )
        if imaging.psf is not None:
            data = ndimage.gaussian_filter(
                data, imaging.psf.in_voxels(spacing), mode="nearest", truncate=4.0
            )
            m = margin
            data = data[m[0] : m[0] + shape[0], m[1] : m[1] + shape[1], m[2] : m[2] + shape[2]]
    return VoxelImage(
        np.ascontiguousarray(data, dtype=np.float64),
        spacing=tuple(spacing),
        origin=tuple(grid.origin),
        periodic=False,
        name="intensity",
    )


def acquire(
    structure,
    *,
    imaging: Imaging | None = None,
    deformation=None,
    shape=None,
    voxel_size=None,
    grid: Grid | None = None,
    seed=None,
) -> VoxelImage:
    """The recorded image of a structure (grey levels of the bits of the acquisition, with
    its noise): :func:`render`, then :meth:`Acquisition.record
    <morphogen.imaging.optics.Acquisition.record>`."""
    imaging = Imaging() if imaging is None else imaging
    out = render(
        structure,
        imaging=imaging,
        deformation=deformation,
        shape=shape,
        voxel_size=voxel_size,
        grid=grid,
    )
    data = imaging.acquisition.record(out.data, seed)
    return VoxelImage(
        data,
        spacing=out.spacing,
        origin=out.origin,
        periodic=False,
        name="grey",
        metadata={"imaging": imaging.to_dict()},
    )
