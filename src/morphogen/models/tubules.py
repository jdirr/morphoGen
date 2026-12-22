"""Tubular composites: aligned tubules in an intertubular matrix (hoof, horn, dentin).

The hoof and the horn of ungulates and the dentin of teeth are fibre composites whose
fibres are tubules. The hoof wall of the horse holds tubules about 220 x 140 um along the
leg, each around a medullary cavity of about 50 um and made of concentric lamellae 5 to 15
um thick, in an intertubular matrix (Chen et al. 2012, section 2.4); the hollow tubules
take half of the wall (Meyers et al. 2008). The intermediate filaments of keratin run along
the tubules in their walls and across them in the matrix (Chen et al. 2012); in the inner
lamellae of the tubules they are cross-helical at 40 to 60 degrees, in the lamellae around
them right-handed helices at 0 to 12 degrees (Wang et al. 2016, Fig. 34). Horn holds
elliptical tubules 40 to 100 um across in a dense laminate, the porosity graded across the
wall (Wang et al. 2016); the tubules of the rhinoceros horn are 300 to 500 um across (Chen
et al. 2012). In dentin, tubules about 1 um across are lined by peritubular dentin,
randomly arranged crystals of hydroxyapatite, in intertubular dentin, a mineralized
collagen (Meyers et al. 2008).

**Geometry.** The tubules are prisms along ``axis`` over ellipses of the section, whose
axes are along the axes ``u`` and ``v`` of the section (the two others, in increasing
order): diameters ``D`` along ``u`` drawn from ``tubule_size`` and ``D / aspect_ratio``
along ``v``. Scaling ``v`` by ``aspect_ratio`` turns them into discs of radii ``D / 2``,
where they are placed without overlap by random sequential addition on the torus of the
box, the largest first, until they take ``tubule_fraction`` of the section (the affine map
keeps the fractions; the addition of identical discs, and of identical aligned ellipses,
jams at about 0.547). With ``gradient``, the fraction varies across the section along ``v``
as ``tubule_fraction (1 + gradient (2t - 1))`` (``t`` from 0 to 1), as the porosity of horn
and hoof varies across the wall: bands about two tubules high each receive tubules, drawn
at random by what they lack, until they reach theirs. In a box that is not periodic, the
torus is the box enlarged by the largest semi-axis.

Each tubule is a lumen (the medullary cavity, phase 2), the ellipse ``lumen_ratio`` times
smaller, in a wall (phase 1) of ``lamellae`` concentric lamellae of equal thickness along
each radius (homothetic ellipses), in the intertubular matrix (phase 0). The filaments of
the lamella ``k`` (from the lumen outward) wind as helices at ``lamella_angles[k]`` from the
axis of the tubule (the list repeated; positive angles right-handed); each lamella of each
tubule is cut into ``sectors`` angular sectors, each a label turned by the frame at its
middle: its axis 3 along the filaments ``f = cos(mu) z + sin(mu) t`` (``t = z x n`` the
tangent, ``n`` the outward normal of the ellipse), its axis 1 along ``n``. The matrix is
one label, its filaments at ``matrix_angle`` from the axis in the plane of the axis and of
``u``; each lumen is a label. :attr:`TubuleStructure.orientations` holds the Bunge angles
of the labels, those that ``homogenize(image, materials, grains=labels, orientations=...)``
takes.

**Closed forms.** The fractions are exact: ``pi a b`` per tubule and ``lumen_ratio^2`` of
it in its lumen (the ellipses cut by the faces of a box that is not periodic as polygons
of 4096 sides). Along the tubules, isotropic phases of one Poisson's ratio carry uniform
strains: the axial Young's modulus is the rule of mixtures ``sum_k phi_k E_k`` whatever the
section (:meth:`TubuleStructure.axial_modulus`). Across them, the composite cylinder
assemblage of Hashin and Rosen (1964) nested twice, the lumen in its wall then the tubule
in its matrix, estimates the transversely isotropic stiffness of circular tubules
(:func:`tubule_cylinders`; elliptical tubules as the circles of their areas). At the scale
of the keratin, the short-fibre model of Kitchener and Vincent (Wang et al. 2016, Eqs. 10
to 13) gives the modulus of the filaments in their matrix (:func:`short_fibre_modulus`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.spatial import cKDTree

from morphogen import settings
from morphogen._jit import njit
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.planar import pixel_centres, plane_axes
from morphogen.models.wood import _clipped_area, _ellipse_distance
from morphogen.orientations import matrix_to_euler
from morphogen.seeding import SeedLike, make_rng

MATRIX, WALL, LUMEN = 0, 1, 2
#: The coverage at which the random sequential addition of identical discs jams
#: (Hinrichsen, Feder and Jossang 1986), and so that of identical aligned ellipses
JAMMING = 0.547
#: Sides of the polygons of the ellipses cut by the faces of a box that is not periodic
_SIDES = 4096
#: Candidates of the random sequential addition drawn at once, and the most per tubule
_BATCH = 256
_ATTEMPTS = 1_000_000
#: Pixels of the section per query (bounds the memory of large grids)
_CHUNK = 1 << 18
#: Tubules nearest a point whose ellipses give its implicit functions
_NEAREST = 8


# ----------------------------------------------------------------------------------------
# Closed forms


def short_fibre_modulus(
    fibre_modulus: float,
    matrix_shear: float,
    matrix_poisson: float,
    fibre_fraction: float,
    radius: float,
    half_length: float,
) -> float:
    """The modulus of short fibres in a matrix by the modified rule of mixtures of
    Kitchener and Vincent (Wang et al. 2016, Eqs. 10 to 13): ``E_c = E_f V_f [1 -
    tanh(beta L) / (beta L)] + E_m V_m``, ``E_m = 2 (1 + nu) G_m``, ``beta = [2 G_m / (E_f
    r^2 ln(R / r))]^(1/2)`` and ``ln(R / r) = 0.5 ln[2 pi / (sqrt(3) V_f)]`` (hexagonal
    packing), ``r`` the radius of the fibres and ``L`` their half length."""
    ef, gm, vf = float(fibre_modulus), float(matrix_shear), float(fibre_fraction)
    if not (ef > 0.0 and gm > 0.0 and 0.0 < vf < 1.0 and radius > 0.0 and half_length > 0.0):
        raise ValueError("short_fibre_modulus: positive moduli and sizes, a fraction in (0, 1)")
    em = 2.0 * (1.0 + float(matrix_poisson)) * gm
    log_ratio = 0.5 * math.log(2.0 * math.pi / (math.sqrt(3.0) * vf))
    beta = math.sqrt(2.0 * gm / (ef * radius**2 * log_ratio))
    bl = beta * half_length
    return ef * vf * (1.0 - math.tanh(bl) / bl) + em * (1.0 - vf)


def tubule_cylinders(
    lumen, wall, matrix, lumen_fraction: float, tubule_fraction: float, *, transverse_shear="gscs"
) -> np.ndarray:
    """The stiffness (6 x 6, Voigt, the axis 3 along the tubules) of circular tubules by the
    composite cylinder assemblage nested twice (Hashin and Rosen 1964,
    :func:`~morphogen.homogenization.unidirectional.composite_cylinders`): the ``lumen``
    (None or a void: empty) in its ``wall`` at ``lumen_fraction`` of the tubule, then the
    tubule in its ``matrix`` at ``tubule_fraction`` of the section. The materials are
    isotropic or transversely isotropic about the axis of the tubules."""
    from morphogen.homogenization.materials import Material
    from morphogen.homogenization.unidirectional import composite_cylinders

    def solid(material, scale):
        if material is None or material.void:  # an empty lumen, as a vanishing stiffness
            return Material(young=1e-12 * scale, poisson=0.0)
        return material

    def hexagonal(unidirectional):
        h = unidirectional.moduli
        return Material.hexagonal(h.k + h.m, h.k - h.m, h.l, h.n, h.p)

    lf, tf = float(lumen_fraction), float(tubule_fraction)
    if not (0.0 <= lf <= 1.0 and 0.0 <= tf < 1.0):
        raise ValueError("tubule_cylinders: fractions in [0, 1]")
    scale = float(np.abs(np.asarray(matrix.matrix("elastic"))).max())
    if lf >= 1.0:
        tubule = solid(lumen, scale)
    elif lf <= 0.0:
        tubule = wall
    else:
        inner = composite_cylinders(
            solid(lumen, scale), wall, lf, transverse_shear=transverse_shear
        )
        tubule = hexagonal(inner)
    out = composite_cylinders(solid(tubule, scale), matrix, tf, transverse_shear=transverse_shear)
    return out.moduli.stiffness


@njit(cache=True)
def _signed_ellipses(dx, dy, a, b, out):
    """Signed distances (negative inside) of the points ``(dx, dy)`` from their centres to
    the ellipses of semi-axes ``a`` and ``b`` (along the axes)."""
    for i in range(dx.shape[0]):
        if a[i] <= 0.0 or b[i] <= 0.0:
            out[i] = math.hypot(dx[i], dy[i])
            continue
        d = _ellipse_distance(dx[i], dy[i], a[i], b[i])
        inside = (dx[i] / a[i]) ** 2 + (dy[i] / b[i]) ** 2 < 1.0
        out[i] = -d if inside else d


def _ellipse_polygon(cu: float, cv: float, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """The vertices (counterclockwise) of a polygon of :data:`_SIDES` sides of the area of
    the ellipse of centre ``(cu, cv)`` and semi-axes ``a``, ``b``."""
    t = np.linspace(0.0, 2.0 * math.pi, _SIDES, endpoint=False)
    scale = math.sqrt(2.0 * math.pi / (_SIDES * math.sin(2.0 * math.pi / _SIDES)))
    return cu + scale * a * np.cos(t), cv + scale * b * np.sin(t)


# ----------------------------------------------------------------------------------------
# Placement


def _sequential_addition(rng, radii, lower, upper, rows) -> np.ndarray:
    """Centres of discs of ``radii`` (in this order) placed one by one at random on the
    torus of the rectangle ``[lower, upper)`` without overlap, the second coordinate of the
    centre ``i`` in the band ``rows[i]`` (its two ends)."""
    n = len(radii)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    lengths = upper - lower
    centres = np.empty((n, 2))
    for i in range(n):
        r = radii[i]
        placed = centres[:i]
        lo, hi = rows[i]
        for _ in range(0, _ATTEMPTS, _BATCH):
            cand = np.column_stack([lower[0] + rng.random(_BATCH) * lengths[0],
                                    lo + rng.random(_BATCH) * (hi - lo)])  # fmt: skip
            if i == 0:
                centres[0] = cand[0]
                break
            d = cand[:, None, :] - placed[None, :, :]
            d -= lengths * np.round(d / lengths)
            ok = np.all(np.einsum("cnk,cnk->cn", d, d) >= (r + radii[:i]) ** 2, axis=1)
            if ok.any():
                centres[i] = cand[np.argmax(ok)]
                break
        else:
            raise ValueError(
                f"tubule_fraction: no room for the tubule {i + 1} of {n} after {_ATTEMPTS} "
                f"attempts; the random sequential addition jams near {JAMMING} (identical tubules)"
            )
    return centres


# ----------------------------------------------------------------------------------------
# Realizations


@register_kind
class TubuleStructure(Microstructure):
    """Tubules along ``axis`` (:class:`Tubules`): ``centres`` in the section (``u``,
    ``v``), ``sizes`` their diameters along ``u`` (``sizes / aspect`` along ``v``), their
    lumens ``lumen_ratio`` times smaller, ``lamellae`` lamellae in their walls whose
    filaments wind at ``angles`` (degrees, repeated), cut into ``sectors``; the filaments of
    the matrix at ``matrix_angle``.

    Labels: the matrix (0), then for each tubule its lumen and the sectors of its lamellae
    (lamella by lamella); ``orientations`` holds their Bunge angles (degrees),
    ``filament_directions`` the axes 3 of their frames."""

    kind = "tubules"
    pointwise = True
    has_labels = True

    def __init__(
        self,
        domain,
        axis,
        centres,
        sizes,
        aspect=1.0,
        lumen_ratio=0.0,
        lamellae=1,
        angles=(0.0,),
        sectors=1,
        matrix_angle=90.0,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        self.axis = int(axis)
        self.centres = np.asarray(centres, dtype=float).reshape(-1, 2)
        self.sizes = np.asarray(sizes, dtype=float).reshape(-1)
        if len(self.sizes) != len(self.centres):
            raise ValueError("tubules: one size per centre")
        self.aspect = float(aspect)
        self.lumen_ratio = float(lumen_ratio)
        self.lamellae = int(lamellae)
        self.angles = tuple(float(a) for a in angles)
        self.sectors = int(sectors)
        self.matrix_angle = float(matrix_angle)
        self._setup()

    def _setup(self) -> None:
        d = self.domain
        self._u, self._v = plane_axes(self.axis)
        lo = np.asarray(d.lower, dtype=float)
        ln = np.asarray(d.lengths, dtype=float)
        self._lower = np.array([lo[self._u], lo[self._v]])
        self._lengths = np.array([ln[self._u], ln[self._v]])
        self._scale = np.array([1.0, self.aspect])  # the section scaled: the tubules discs
        self._radii = 0.5 * self.sizes
        n = len(self.sizes)
        self._stride = 1 + self.lamellae * self.sectors
        self.n_labels = 1 + n * self._stride
        self._tree = None
        if n:
            rmax = float(self._radii.max())
            extra = np.sqrt(np.maximum(rmax**2 - self._radii**2, 0.0))
            pts = (self.centres - self._lower) * self._scale
            box = None
            if d.periodic:
                box = [*(self._lengths * self._scale), 4.0 * rmax + 1.0]
                pts = np.mod(pts, self._lengths * self._scale)
            self._tree = cKDTree(np.column_stack([pts, extra]), boxsize=box)
            self._near = cKDTree(pts, boxsize=None if box is None else box[:2])
            self._scaled = pts
            self._rmax = rmax
        self._frames()

    def _frames(self) -> None:
        """The frames (rows: axes 1, 2, 3 in the axes of the sample) of the labels."""
        e = np.eye(3)
        z, eu, ev = e[self.axis], e[self._u], e[self._v]
        frames = np.empty((self.n_labels, 3, 3))
        m = math.radians(self.matrix_angle)
        fm = math.cos(m) * z + math.sin(m) * eu
        frames[0] = [ev, np.cross(fm, ev), fm]
        a, b = 1.0, 1.0 / self.aspect
        psi = 2.0 * math.pi * (np.arange(self.sectors) + 0.5) / self.sectors
        normal = np.column_stack([b * np.cos(psi), a * np.sin(psi)])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        sector_frames = np.empty((self.lamellae, self.sectors, 3, 3))
        for k in range(self.lamellae):
            mu = math.radians(self.angles[k % len(self.angles)])
            for s in range(self.sectors):
                nv = normal[s, 0] * eu + normal[s, 1] * ev
                t = np.cross(z, nv)
                f = math.cos(mu) * z + math.sin(mu) * t
                sector_frames[k, s] = [nv, np.cross(f, nv), f]
        block = np.concatenate([np.eye(3)[None], sector_frames.reshape(-1, 3, 3)])
        if len(self.sizes):
            frames[1:] = np.tile(block, (len(self.sizes), 1, 1))
        self.orientations = matrix_to_euler(frames)
        self.filament_directions = frames[:, 2, :]

    @property
    def label_phases(self) -> np.ndarray:
        """The phase of each label: the matrix, the lumen and the sectors of each tubule."""
        phases = np.full(self.n_labels, WALL, dtype=np.uint8)
        phases[1 :: self._stride] = LUMEN
        phases[0] = MATRIX
        return phases

    # -- point queries ---------------------------------------------------------------------

    def _locate2(self, q: np.ndarray) -> dict:
        """For points ``q`` of the section (``u``, ``v``): the tubule ``i`` that holds each
        (or the nearest in power distance, ``inside`` False), the offset to its centre in
        the scaled section and the radius ``rho`` there in units of its radius."""
        q = np.asarray(q, dtype=float).reshape(-1, 2)
        n = len(q)
        if self._tree is None:
            return {"inside": np.zeros(n, bool), "i": np.zeros(n, np.int64),
                    "offset": np.full((n, 2), np.inf), "rho": np.full(n, np.inf)}  # fmt: skip
        s = (q - self._lower) * self._scale
        if self.domain.periodic:
            s = np.mod(s, self._lengths * self._scale)
        dist, i = self._tree.query(np.column_stack([s, np.zeros(n)]), k=1,
                                   workers=settings.workers())  # fmt: skip
        inside = dist <= self._rmax * (1.0 + 1e-12)
        offset = s - (self.centres[i] - self._lower) * self._scale
        if self.domain.periodic:
            period = self._lengths * self._scale
            offset -= period * np.round(offset / period)
        rho = np.hypot(offset[:, 0], offset[:, 1]) / self._radii[i]
        return {"inside": inside & (rho < 1.0), "i": i, "offset": offset, "rho": rho, "s": s}

    def _phase_label(self, loc: dict) -> tuple[np.ndarray, np.ndarray]:
        lam = self.lumen_ratio
        inside, i, rho = loc["inside"], loc["i"], loc["rho"]
        lumen = inside & (rho < lam)
        wall = inside & ~lumen
        phase = np.full(len(rho), MATRIX, dtype=np.uint8)
        phase[wall] = WALL
        phase[lumen] = LUMEN
        label = np.zeros(len(rho), dtype=np.int64)
        base = 1 + i * self._stride
        label[lumen] = base[lumen]
        if wall.any():
            k = np.minimum(((rho[wall] - lam) / (1.0 - lam) * self.lamellae).astype(np.int64),
                           self.lamellae - 1)  # fmt: skip
            psi = np.mod(np.arctan2(loc["offset"][wall, 1], loc["offset"][wall, 0]), 2 * math.pi)
            s = np.minimum((psi / (2 * math.pi) * self.sectors).astype(np.int64),
                           self.sectors - 1)  # fmt: skip
            label[wall] = base[wall] + 1 + k * self.sectors + s
        return phase, label

    def _functions2(self, loc: dict) -> dict[int, np.ndarray]:
        """The implicit functions of the phases, from the signed distances to the outer
        ellipses and to the lumens of the tubules nearest each point (:data:`_NEAREST`, in
        the scaled section): the lumens their minimum, the walls the minimum of ``max(outer,
        -lumen)``, the matrix minus the minimum of the outer distances."""
        phases = self.implicit_phases()
        if self._tree is None:  # no tubule: all matrix
            return {MATRIX: np.full(len(loc["rho"]), -float(self._lengths.max()))}
        s = loc["s"]
        n, k = len(s), min(len(self.sizes), _NEAREST)
        _, idx = self._near.query(s, k=k, workers=settings.workers())
        idx = np.asarray(idx).reshape(n, k)
        off = s[:, None, :] - self._scaled[idx]
        if self.domain.periodic:
            period = self._lengths * self._scale
            off -= period * np.round(off / period)
        dx = np.ascontiguousarray(off[..., 0].ravel())
        dy = np.ascontiguousarray(off[..., 1].ravel() / self.aspect)
        a = self._radii[idx].ravel()
        b = a / self.aspect
        outer = np.empty(n * k)
        _signed_ellipses(dx, dy, a, b, outer)
        outer = outer.reshape(n, k)
        out = {MATRIX: -outer.min(axis=1)}
        lam = self.lumen_ratio
        if LUMEN in phases:
            inner = outer
            if lam < 1.0:
                inner = np.empty(n * k)
                _signed_ellipses(dx, dy, lam * a, lam * b, inner)
                inner = inner.reshape(n, k)
            out[LUMEN] = inner.min(axis=1)
            if WALL in phases:
                out[WALL] = np.maximum(outer, -inner).min(axis=1)
        else:
            out[WALL] = outer.min(axis=1)
        return out

    def _section_points(self, q) -> dict:
        return self._locate2(np.asarray(q, dtype=float).reshape(-1, 3)[:, [self._u, self._v]])

    def phases_at(self, points) -> np.ndarray:
        """The phases of points (uint8)."""
        return self._phase_label(self._section_points(points))[0]

    def labels_at(self, points) -> np.ndarray:
        """The labels of points."""
        return self._phase_label(self._section_points(points))[1]

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == WALL

    def implicit_phases(self) -> list[int]:
        out = [MATRIX]
        if len(self.sizes) and self.lumen_ratio < 1.0:
            out.append(WALL)
        if len(self.sizes) and self.lumen_ratio > 0.0:
            out.append(LUMEN)
        return out

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The implicit functions of the phases at points (signed distances to the ellipses
        of the tubules), clipped to ``[-reach, reach]``."""
        values = self._functions2(self._section_points(points))
        return {k: np.clip(f, -reach, reach) for k, f in values.items()}

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The implicit function of phase 1 (the walls of the tubules)."""
        values = self.phase_level_sets_at(points, reach)
        if WALL not in values:
            raise NotImplementedError("tubules: no walls (lumen_ratio 1)")
        return values[WALL]

    # -- grids -----------------------------------------------------------------------------

    def _on_grid(self, grid: Grid, what: str, phase: int | None = None) -> np.ndarray:
        """``phase``, ``label`` or the ``function`` of a phase on a grid: the section,
        extruded along the axis."""
        points, (nu, nv) = pixel_centres(grid, (self._u, self._v))
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float32}[what]
        flat = np.empty(len(points), dtype=dtype)
        for start in range(0, len(points), _CHUNK):
            stop = min(len(points), start + _CHUNK)
            loc = self._locate2(points[start:stop])
            if what == "function":
                flat[start:stop] = self._functions2(loc)[phase]
            else:
                flat[start:stop] = self._phase_label(loc)[0 if what == "phase" else 1]
        na = int(grid.shape[self.axis])
        out = np.broadcast_to(flat.reshape(nu, nv)[:, :, None], (nu, nv, na))
        return np.ascontiguousarray(np.moveaxis(out, [0, 1, 2], [self._u, self._v, self.axis]))

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, "phase") == WALL).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): the matrix, the lumens and the sectors of the
        lamellae of the walls."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid (see
        :meth:`phase_level_sets_at`)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "function", phase)
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=self.image_metadata())

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 (the walls) on a grid."""
        return self.phase_level_set(WALL, shape, voxel_size=voxel_size, grid=grid)

    # -- exact measures --------------------------------------------------------------------

    def _areas(self, ratio: float) -> np.ndarray:
        """The areas in the box of the ellipses of the tubules scaled by ``ratio``."""
        a = ratio * self._radii
        b = a / self.aspect
        full = math.pi * a * b
        if self.domain.periodic or not len(a):
            return full
        lo, hi = self._lower, self._lower + self._lengths
        c = self.centres
        inside = (c[:, 0] - a >= lo[0]) & (c[:, 0] + a <= hi[0]) & (c[:, 1] - b >= lo[1]) & (
            c[:, 1] + b <= hi[1])  # fmt: skip
        out = full.copy()
        hx = np.array([1.0, -1.0, 0.0, 0.0])
        hy = np.array([0.0, 0.0, 1.0, -1.0])
        hc = np.array([hi[0], -lo[0], hi[1], -lo[1]])
        for j in np.nonzero(~inside)[0]:
            if a[j] <= 0.0:
                continue
            vx, vy = _ellipse_polygon(c[j, 0], c[j, 1], a[j], b[j])
            out[j] = _clipped_area(vx, vy, hx, hy, hc)
        return out

    def phase_fractions(self) -> dict[int, float]:
        """Volume fractions of the phases, exact (the ellipses cut by the faces of a box that
        is not periodic as polygons of 4096 sides of their areas: to about 1e-7)."""
        total = float(np.prod(self._lengths))
        tubules = float(self._areas(1.0).sum()) / total
        lumens = float(self._areas(self.lumen_ratio).sum()) / total if self.lumen_ratio else 0.0
        out = {MATRIX: 1.0 - tubules, WALL: tubules - lumens, LUMEN: lumens}
        return {k: out[k] for k in self.implicit_phases()}

    def axial_modulus(self, materials) -> float:
        """The Young's modulus along the tubules by the rule of mixtures of the exact
        fractions, ``materials`` the isotropic materials of the phases (a void or no material
        for the lumens): exact for one Poisson's ratio."""
        fractions = self.phase_fractions()
        total = 0.0
        for k, f in fractions.items():
            m = materials.get(k)
            if m is None or m.void:
                continue
            if m.stiffness is not None:
                raise ValueError("axial_modulus: isotropic materials")
            total += f * float(m.young)
        return total

    def cylinder_stiffness(self, materials, *, transverse_shear: str = "gscs") -> np.ndarray:
        """The stiffness (6 x 6, Voigt, in the axes of the sample) of the composite cylinders
        of :func:`tubule_cylinders` with the exact fractions of the realization (the
        tubules as circles of their areas)."""
        from morphogen.models.crossed_lamellar import _in_axes

        fractions = self.phase_fractions()
        tubules = fractions.get(WALL, 0.0) + fractions.get(LUMEN, 0.0)
        local = tubule_cylinders(materials.get(LUMEN), materials.get(WALL), materials[MATRIX],
                                 self.lumen_ratio**2, tubules,
                                 transverse_shear=transverse_shear)  # fmt: skip
        e = np.eye(3)
        rows = np.array([e[self._u], e[self._v], e[self.axis]])  # the local axes
        return _in_axes(local, rows.T)

    def statistics(self) -> dict:
        """The number of tubules, their exact fraction of the section, the mean of their
        diameters along ``u`` and the smallest gap between two of them, in units of the sum
        of their radii (in the section scaled along ``v``: 0 when they touch)."""
        n = len(self.sizes)
        gap = math.inf
        if n > 1:  # among the nearest neighbours of each tubule
            pts = (self.centres - self._lower) * self._scale
            box = None
            if self.domain.periodic:
                box = self._lengths * self._scale
                pts = np.mod(pts, box)
            k = min(n, 9)
            dist, idx = cKDTree(pts, boxsize=box).query(pts, k=k)
            sums = self._radii[:, None] + self._radii[idx]
            gap = float(np.min(dist[:, 1:] / sums[:, 1:]) - 1.0)
        fr = self.phase_fractions()
        return {
            "n_tubules": n,
            "tubule_fraction": float(fr.get(WALL, 0.0) + fr.get(LUMEN, 0.0)),
            "mean_size": float(self.sizes.mean()) if n else 0.0,
            "min_gap": gap,
        }

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        return {"n_tubules": len(self.sizes), "n_labels": self.n_labels}

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "centres": self.centres.tolist(),
            "sizes": self.sizes.tolist(),
            "aspect": self.aspect,
            "lumen_ratio": self.lumen_ratio,
            "lamellae": self.lamellae,
            "angles": list(self.angles),
            "sectors": self.sectors,
            "matrix_angle": self.matrix_angle,
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        return cls(domain, g["axis"], g["centres"], g["sizes"], g.get("aspect", 1.0),
                   g.get("lumen_ratio", 0.0), g.get("lamellae", 1), g.get("angles", (0.0,)),
                   g.get("sectors", 1), g.get("matrix_angle", 90.0), **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------------
# Model


@register
@dataclass(frozen=True)
class Tubules(Model):
    """Aligned tubules in an intertubular matrix: the hoof wall, horn, dentin (Chen et al.
    2012; Wang et al. 2016; Meyers et al. 2008)."""

    name = "tubules"
    family = "Bio-inspired structures"
    phases: ClassVar[dict[int, str]] = {MATRIX: "intertubular matrix", WALL: "tubule walls",
                                        LUMEN: "lumens"}  # fmt: skip
    count_label = "tubules"
    has_level_set: ClassVar[bool] = False

    tubule_size: Distribution = param(
        doc="Outer diameter of the tubules along the first axis of the section",
        kind="distribution",
        unit="length",
    )
    tubule_fraction: float = param(
        0.3, doc="Fraction of the section taken by the tubules (walls and lumens)", kind="fraction"
    )
    aspect_ratio: float = param(
        1.0,
        doc="Diameter of the tubules along the first axis of the section over that along the "
        "second (elliptical tubules)",
    )
    lumen_ratio: float = param(
        0.3,
        doc="Diameter of the lumens (the medullae) over that of their tubules: 0 solid "
        "tubules, 1 bare pores",
        kind="fraction",
    )
    lamellae: int = param(1, doc="Concentric lamellae of the walls, of equal thickness", kind="int")
    lamella_angles: tuple[float, ...] = param(
        (0.0,),
        doc="Helical angle of the filaments of each lamella from the axis of the tubules, from "
        "the lumen outward (degrees, the list repeated; positive: right-handed)",
        kind="floats",
    )
    sectors: int = param(
        8, doc="Angular sectors of each lamella, each a label turned by its frame", kind="int"
    )
    matrix_angle: float = param(
        90.0,
        doc="Angle of the filaments of the intertubular matrix with the tubules (degrees), in "
        "the plane of the axis and of the first axis of the section",
        unit="deg",
    )
    gradient: float = param(
        0.0,
        doc="Gradient of the fraction of the tubules across the section along its second "
        "axis: tubule_fraction (1 + gradient (2t - 1)), t from 0 to 1 (in [-1, 1])",
    )
    axis: int = param(2, doc="Axis of the tubules (0: x, 1: y, 2: z)", kind="int")

    def _validate(self) -> None:
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        if not 0.0 < self.tubule_fraction < JAMMING:
            raise ValueError(
                f"tubule_fraction: in (0, {JAMMING}), the jamming of the random sequential "
                f"addition, got {self.tubule_fraction!r}"
            )
        if not self.aspect_ratio > 0.0:
            raise ValueError("aspect_ratio: positive")
        if not 0.0 <= self.lumen_ratio <= 1.0:
            raise ValueError(f"lumen_ratio: in [0, 1], got {self.lumen_ratio!r}")
        if self.lamellae < 1 or self.sectors < 1:
            raise ValueError("lamellae, sectors: at least 1")
        if not self.lamella_angles or not all(-90.0 <= a <= 90.0 for a in self.lamella_angles):
            raise ValueError("lamella_angles: angles in [-90, 90] degrees")
        if not -1.0 <= self.gradient <= 1.0:
            raise ValueError(f"gradient: in [-1, 1], got {self.gradient!r}")
        if self.tubule_fraction * (1.0 + abs(self.gradient)) >= JAMMING:
            raise ValueError(
                f"tubule_fraction, gradient: the densest part of the section, "
                f"{self.tubule_fraction * (1.0 + abs(self.gradient)):g}, beyond the jamming of "
                f"the random sequential addition ({JAMMING})"
            )

    @property
    def mean_area(self) -> float:
        """The mean area of the section of a tubule, ``pi E[D^2] / (4 aspect_ratio)``."""
        return math.pi * self.tubule_size.moment(2) / (4.0 * self.aspect_ratio)

    def active_phases(self) -> dict[int, str]:
        out = {MATRIX: self.phases[MATRIX]}
        if self.lumen_ratio < 1.0:
            out[WALL] = self.phases[WALL]
        if self.lumen_ratio > 0.0:
            out[LUMEN] = self.phases[LUMEN]
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> TubuleStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        u, v = plane_axes(self.axis)
        lower = np.asarray(domain.lower, dtype=float)[[u, v]]
        lengths = np.asarray(domain.lengths, dtype=float)[[u, v]]
        periodic = bool(domain.periodic)
        margin = 0.0 if periodic else 0.5 * self.tubule_size.upper()
        lo = lower - np.array([margin, margin / self.aspect_ratio])
        hi = lower + lengths + np.array([margin, margin / self.aspect_ratio])
        # the fraction aimed at across v, f (1 + gradient (2t - 1)) with t from 0 to 1 across
        # the box, by bands about two tubules high (one band without a gradient)
        bands = 1
        if self.gradient:
            height = (hi[1] - lo[1]) * self.aspect_ratio
            bands = max(2, int(height / (2.0 * self.tubule_size.mean())))
        edges = np.linspace(lo[1], hi[1], bands + 1)
        mid = 0.5 * (edges[1:] + edges[:-1])
        g = abs(self.gradient)  # (constant beyond the faces of the box)
        local = self.tubule_fraction * np.clip(
            1.0 + self.gradient * (2.0 * (mid - lower[1]) / lengths[1] - 1.0), 1.0 - g, 1.0 + g
        )
        targets = local * np.diff(edges) * (hi[0] - lo[0])
        sizes = []  # the areas drawn until the targets are reached, the closest count
        total = 0.0
        target = float(targets.sum())
        while total < target:
            d = float(self.tubule_size.sample(rng, 1)[0])
            sizes.append(d)
            total += math.pi * d * d / (4.0 * self.aspect_ratio)
        if sizes:
            last = math.pi * sizes[-1] ** 2 / (4.0 * self.aspect_ratio)
            if total - target > target - (total - last):
                sizes.pop()
        sizes = np.sort(np.asarray(sizes))[::-1]
        deficit = targets.copy()  # each tubule in a band, at random by what the bands lack
        rows = np.empty((len(sizes), 2))
        for k, d in enumerate(sizes):
            w = np.maximum(deficit, 0.0)
            b = int(rng.choice(bands, p=w / w.sum())) if w.sum() > 0 else int(np.argmax(targets))
            deficit[b] -= math.pi * d * d / (4.0 * self.aspect_ratio)
            rows[k] = edges[b : b + 2]
        scale = np.array([1.0, self.aspect_ratio])
        centres = _sequential_addition(rng, 0.5 * sizes, lo * scale, hi * scale,
                                       rows * self.aspect_ratio) / scale  # fmt: skip
        return TubuleStructure(
            domain,
            self.axis,
            centres,
            sizes,
            self.aspect_ratio,
            self.lumen_ratio,
            self.lamellae,
            self.lamella_angles,
            self.sectors,
            self.matrix_angle,
            model=self,
            seed=seed_info,
        )

    def expected_count(self, domain: Domain) -> float:
        """Mean number of tubules in the section of the domain."""
        u, v = plane_axes(self.axis)
        return self.tubule_fraction * float(domain.lengths[u] * domain.lengths[v]) / self.mean_area

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The expected fractions of the phases and the number of tubules per unit area of
        the section."""
        f, lam2 = self.tubule_fraction, self.lumen_ratio**2
        return {
            "volume_fraction": f * (1.0 - lam2),
            "lumen_fraction": f * lam2,
            "matrix_fraction": 1.0 - f,
            "tubule_density": f / self.mean_area,
            "jamming": JAMMING,
        }
