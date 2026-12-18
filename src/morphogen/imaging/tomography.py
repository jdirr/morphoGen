"""Virtual X-ray tomography of structures: the attenuation of their phases projected through
the geometry of a tomograph, recorded as photon counts and reconstructed, by TomoJAX
(Manchester 2026), with the exact structure as the ground truth.

Where :func:`~morphogen.imaging.render.render` blurs the voxel means of a structure by a
Gaussian and adds white noise, a virtual scan gives the image that a tomograph would
reconstruct: the streaks of few views, the correlated noise of filtered backprojection, the
blur along the axis of laminography (its missing cone of frequencies) and the artefacts of
the cone beam far from the central plane.

**The object.** Each phase has its linear attenuation coefficient ``μ`` (per unit length of
the structure; :attr:`Tomograph.attenuation`). The truth is ``μ`` averaged over the voxels
of a grid ``oversampling`` times finer than the reconstruction (partial volumes from
``supersampling^3`` points per fine voxel, :func:`~morphogen.imaging.render.render`), so
that the data are not made by the operator that inverts them. The box of the structure
lies in air (``μ = 0``) and turns about its ``axis`` (z by default).

**The projections.** The line integrals ``p = ∫ μ ds`` of the fine truth are taken over a
detector ``oversampling`` times finer than the reconstruction voxels (times the
magnification of a cone beam), by the Joseph projector of TomoJAX. Each detector pixel
records the mean of the transmissions ``exp(-p)`` of its sub-pixels (the nonlinear partial
volume of the edges), blurred by a Gaussian of ``blur`` pixels (focal spot, scintillator).
With ``photons`` counts per pixel in the open beam, the counts are Poisson, ``N ~ P(N_0 t)``,
and the measured line integral is ``-ln(N / N_0)``: its variance is ``1 / (N_0 t)``, larger
behind the dense parts. The detector covers the whole sample at every view (no
truncation).

**Geometries.** ``"parallel"``: a synchrotron beam, views over 180 degrees. ``"laminography"``:
the axis tilted by ``tilt`` degrees from the perpendicular to the beam, towards it, views
over 360 degrees; flat samples (sheets, plates) with their normal along the axis.
``"cone"``: a laboratory tomograph whose beam opens by ``cone_angle`` degrees over the
sample, with the detector at ``magnification`` times the distance from the source to the
axis, views over 360 degrees.

**Reconstruction.** By TomoJAX: filtered backprojection (FDK in a cone beam), CGLS, SIRT,
FISTA with total variation, among others (``method``; ``"auto"`` lets TomoJAX choose from
the geometry). The volume is the attenuation on the grid of the structure,
:meth:`VirtualScan.grey` its grey levels on 8 or 16 bits.

TomoJAX (``pip install "morphogen[tomo]"``, or ``tomojax[cuda12]`` for NVIDIA GPUs) runs on
Linux and macOS; on Windows, in WSL.

Manchester, T. (2026). TomoJAX: fast, exact-transpose X-ray tomography in JAX and CUDA.
https://github.com/tristanmanchester/tomojax
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.imaging.optics import Acquisition
from morphogen.imaging.render import Imaging, image_grid, render

#: The geometries of :class:`Tomograph`
GEOMETRIES = ("parallel", "laminography", "cone")

#: Detector pixels added on each side of the footprint of the sample
_MARGIN = 2

#: Values of the fine projections held at once (about 256 MB of float32)
_CHUNK = 1 << 26


def _tomojax():
    message = (
        "virtual tomography needs TomoJAX (pip install 'morphogen[tomo]'), which runs on "
        "Linux and macOS (on Windows, in WSL)"
    )
    if sys.platform == "win32":  # TomoJAX imports, but its projectors need fcntl and resource
        raise ImportError(message)
    try:
        import tomojax
    except ImportError as exc:
        raise ImportError(message) from exc
    return tomojax


@dataclass(frozen=True)
class Tomograph:
    """A tomograph and its reconstruction: the linear ``attenuation`` of each phase (per
    unit length of the structure), the ``geometry`` (``"parallel"``, ``"laminography"`` or
    ``"cone"``), the number of ``views`` over an ``arc`` of degrees (180 in parallel beam,
    360 otherwise, by default), the ``tilt`` of the axis of laminography (degrees), the
    ``cone_angle`` (degrees) and ``magnification`` of a cone beam, the ``photons`` per pixel
    of the open beam (None: no noise), the ``blur`` of the detector (Gaussian, standard
    deviation in pixels), the ``oversampling`` of the truth and of the detector, the
    ``supersampling`` of its partial volumes, the ``axis`` of the structure about which it
    turns (0, 1 or 2), and the reconstruction ``method`` with its ``iterations``,
    ``tv_weight`` and ``nonnegative`` constraint (None: TomoJAX's defaults)."""

    attenuation: dict = field(default_factory=lambda: {0: 0.0, 1: 1.0})
    geometry: str = "parallel"
    views: int = 360
    arc: float | None = None
    tilt: float = 30.0
    cone_angle: float = 10.0
    magnification: float = 4.0
    photons: float | None = None
    blur: float = 0.0
    oversampling: int = 2
    supersampling: int = 2
    axis: int = 2
    method: str = "fbp"
    iterations: int | None = None
    tv_weight: float | None = None
    nonnegative: bool | None = None

    def __post_init__(self) -> None:
        mu = {int(k): float(v) for k, v in dict(self.attenuation).items()}
        if not mu:
            raise ValueError("attenuation: the linear attenuation of each phase")
        if any(not (v >= 0.0 and math.isfinite(v)) for v in mu.values()):
            raise ValueError("attenuation: finite coefficients, not negative")
        object.__setattr__(self, "attenuation", mu)
        if self.geometry not in GEOMETRIES:
            raise ValueError(f"geometry: one of {GEOMETRIES}, not {self.geometry!r}")
        if int(self.views) < 1:
            raise ValueError("views: at least 1")
        object.__setattr__(self, "views", int(self.views))
        if self.arc is not None and not 0.0 < float(self.arc) <= 360.0:
            raise ValueError("arc: between 0 and 360 degrees")
        if not 0.0 < float(self.tilt) < 90.0:
            raise ValueError("tilt: between 0 and 90 degrees")
        if not 0.0 < float(self.cone_angle) < 90.0:
            raise ValueError("cone_angle: between 0 and 90 degrees")
        if not float(self.magnification) > 1.0:
            raise ValueError("magnification: greater than 1")
        if self.photons is not None and not float(self.photons) > 0.0:
            raise ValueError("photons: a positive number of counts per pixel")
        if not float(self.blur) >= 0.0:
            raise ValueError("blur: a standard deviation in pixels, not negative")
        for name in ("oversampling", "supersampling"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name}: at least 1")
            object.__setattr__(self, name, int(getattr(self, name)))
        if int(self.axis) not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        object.__setattr__(self, "axis", int(self.axis))

    @property
    def angles(self) -> np.ndarray:
        """The angles of the views, in degrees."""
        arc = (
            self.arc if self.arc is not None else (180.0 if self.geometry == "parallel" else 360.0)
        )
        return np.linspace(0.0, float(arc), self.views, endpoint=False)

    def to_dict(self) -> dict:
        out = {
            "attenuation": {str(k): v for k, v in self.attenuation.items()},
            "geometry": self.geometry,
            "views": self.views,
            "arc": self.arc,
            "photons": self.photons,
            "blur": float(self.blur),
            "oversampling": self.oversampling,
            "supersampling": self.supersampling,
            "axis": self.axis,
            "method": self.method,
            "iterations": self.iterations,
            "tv_weight": self.tv_weight,
            "nonnegative": self.nonnegative,
        }
        if self.geometry == "laminography":
            out["tilt"] = float(self.tilt)
        if self.geometry == "cone":
            out["cone_angle"] = float(self.cone_angle)
            out["magnification"] = float(self.magnification)
        return out


# -- the axes of TomoJAX ----------------------------------------------------------------


def _axes(axis: int) -> tuple[int, int, int]:
    """The axes of the structure along x, y and z of TomoJAX (z the rotation axis), a
    cyclic permutation."""
    return ((1, 2, 0), (2, 0, 1), (0, 1, 2))[axis]


def _to_zyx(data: np.ndarray, axis: int) -> np.ndarray:
    a = _axes(axis)
    return np.ascontiguousarray(np.transpose(data, (a[2], a[1], a[0])), dtype=np.float32)


def _from_zyx(volume: np.ndarray, axis: int) -> np.ndarray:
    a = _axes(axis)
    return np.ascontiguousarray(np.transpose(volume, np.argsort((a[2], a[1], a[0]))))


def _tj_grid(tj, grid: Grid, axis: int):
    a = _axes(axis)
    n, h = np.asarray(grid.shape), np.asarray(grid.spacing, float)
    return tj.Grid(int(n[a[0]]), int(n[a[1]]), int(n[a[2]]), *(float(h[i]) for i in a))


# -- the geometry -----------------------------------------------------------------------


@dataclass(frozen=True)
class _Setup:
    """The detector of the reconstruction (``nu``, ``nv``, ``du``, ``dv``) and the cone
    beam (``source``: source to axis, ``distance``: source to detector)."""

    nu: int
    nv: int
    du: float
    dv: float
    source: float | None = None
    distance: float | None = None


def _corners(grid: Grid, axis: int) -> np.ndarray:
    a = _axes(axis)
    half = 0.5 * np.asarray(grid.domain.lengths, float)[list(a)]
    signs = np.stack(np.meshgrid(*[[-1.0, 1.0]] * 3, indexing="ij"), -1).reshape(-1, 3)
    return signs * half


def _make(tj, tomograph: Tomograph, grid, setup: _Setup, angles, oversampling: int = 1):
    o = int(oversampling)
    detector = tj.Detector(setup.nu * o, setup.nv * o, setup.du / o, setup.dv / o)
    if tomograph.geometry == "parallel":
        return tj.ParallelGeometry(grid, detector, angles)
    if tomograph.geometry == "laminography":
        return tj.LaminographyGeometry(grid, detector, angles, tilt=float(tomograph.tilt))
    beam = tj.ConeBeam(setup.source, setup.distance)
    return tj.ConeGeometry(grid, detector, angles, beam)


def _setup(tj, tomograph: Tomograph, grid: Grid, tgrid) -> _Setup:
    """The detector that sees the whole box at every view, with pixels of the voxels (at
    the magnification of a cone beam)."""
    corners = _corners(grid, tomograph.axis)
    du, dv = float(tgrid.vx), float(tgrid.vz)
    source = distance = None
    if tomograph.geometry == "cone":
        radius = float(np.hypot(corners[:, 0], corners[:, 1]).max())
        source = radius / math.sin(math.radians(0.5 * tomograph.cone_angle))
        distance = float(tomograph.magnification) * source
        du, dv = du * float(tomograph.magnification), dv * float(tomograph.magnification)
    probe = _make(tj, tomograph, tgrid, _Setup(1, 1, du, dv, source, distance), tomograph.angles)
    points = np.concatenate([corners, np.ones((len(corners), 1))], axis=1)
    umax = vmax = 0.0
    for i in range(tomograph.views):
        world = (np.asarray(probe.pose_matrix(i), float) @ points.T)[:3]
        x, y, z = world
        if tomograph.geometry == "cone":
            scale = distance / (y + source)
            x, z = x * scale, z * scale
        umax, vmax = max(umax, float(np.abs(x).max())), max(vmax, float(np.abs(z).max()))
    nu = 2 * (math.ceil(umax / du - 1e-9) + _MARGIN)
    nv = 2 * (math.ceil(vmax / dv - 1e-9) + _MARGIN)
    return _Setup(nu, nv, du, dv, source, distance)


# -- the scan ---------------------------------------------------------------------------


def _bin(values: np.ndarray, o: int) -> np.ndarray:
    if o == 1:
        return values
    v, nv, nu = values.shape
    return values.reshape(v, nv // o, o, nu // o, o).mean(axis=(2, 4))


def _project(tj, tomograph: Tomograph, setup: _Setup, tgrid, fine_grid, truth_zyx):
    """The transmissions ``exp(-p)`` of the detector pixels, means over their sub-pixels,
    blurred."""
    import jax.numpy as jnp

    o = tomograph.oversampling
    angles = tomograph.angles
    volume = jnp.asarray(truth_zyx)
    per_view = setup.nu * setup.nv * o * o
    step = max(1, _CHUNK // per_view)
    out = np.empty((len(angles), setup.nv, setup.nu))
    for a in range(0, len(angles), step):
        sub = angles[a : a + step]
        geometry = _make(tj, tomograph, tgrid, setup, sub, oversampling=o)
        lines = np.asarray(tj.project(geometry, volume, grid=fine_grid), dtype=np.float64)
        out[a : a + len(sub)] = _bin(
            np.exp(-lines.reshape(len(sub), setup.nv * o, setup.nu * o)), o
        )
    if tomograph.blur > 0.0:
        out = ndimage.gaussian_filter(out, (0.0, tomograph.blur, tomograph.blur), mode="nearest")
    return out


def _measure(transmission: np.ndarray, photons: float | None, rng) -> np.ndarray:
    """The measured line integrals ``-ln(N / N_0)``, ``N`` Poisson of mean ``N_0 t`` (at
    least one count), or ``-ln t`` without noise."""
    if photons is None:
        return -np.log(np.clip(transmission, 1e-30, None))
    counts = rng.poisson(float(photons) * np.clip(transmission, 0.0, None))
    return -np.log(np.maximum(counts, 1) / float(photons))


def _plain(info) -> dict:
    """The entries of a solver record that are numbers, strings or flags."""
    out = {}
    for k, v in dict(info).items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        elif isinstance(v, np.generic):
            out[str(k)] = v.item()
    return out


@dataclass(eq=False)
class VirtualScan:
    """A virtual scan: the ``reconstruction`` (attenuation on the grid of the structure),
    the ``truth`` (the attenuation of the structure averaged over the same voxels), the
    ``scan`` of TomoJAX (the measured line integrals and their geometry, to reconstruct
    again), the ``tomograph``, the ``grid`` and the solver's ``info``."""

    reconstruction: VoxelImage
    truth: VoxelImage
    scan: object
    tomograph: Tomograph
    grid: Grid
    info: dict = field(default_factory=dict)

    @property
    def projections(self) -> np.ndarray:
        """The measured line integrals, ``(view, v, u)``."""
        return np.asarray(self.scan.projections)

    def reconstruct(self, method: str | None = None, **options) -> VirtualScan:
        """The same data reconstructed again, by ``method`` with TomoJAX's ``options``
        (``iterations``, ``tv_weight``, ``nonnegative``, ``filter``, ``warm_start``, ...)."""
        tomograph = self.tomograph
        if method is not None:
            tomograph = replace(tomograph, method=method)
        volume, info = _reconstruct(_tomojax(), self.scan, tomograph, options)
        return VirtualScan(
            reconstruction=_image(volume, self.grid, tomograph, info),
            truth=self.truth,
            scan=self.scan,
            tomograph=tomograph,
            grid=self.grid,
            info=info,
        )

    def error(self, mask=None) -> float:
        """The relative error ``||μ_r - μ|| / ||μ||`` of the reconstruction against the
        truth, over the voxels of ``mask`` (all by default)."""
        r = np.asarray(self.reconstruction.data, float)
        t = np.asarray(self.truth.data, float)
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            r, t = r[m], t[m]
        return float(np.linalg.norm(r - t) / max(np.linalg.norm(t), 1e-300))

    def intensity(self, window=None) -> np.ndarray:
        """The reconstruction as fractions of a full scale: the attenuations of ``window``
        (low, high) stretched over ``[0, 1]``. By default the window spans the
        coefficients of the phases, widened by a quarter of their range on each side."""
        lo, hi = window if window is not None else _window(self.tomograph.attenuation)
        return (np.asarray(self.reconstruction.data, float) - lo) / (hi - lo)

    def grey(self, bits: int = 8, window=None) -> VoxelImage:
        """The reconstruction as grey levels of ``bits`` (8 or 16): its :meth:`intensity`
        over the ``window``, clipped and rounded."""
        lo, hi = window if window is not None else _window(self.tomograph.attenuation)
        data = Acquisition(bits=bits).record(self.intensity((lo, hi)))
        return VoxelImage(
            data,
            spacing=self.reconstruction.spacing,
            origin=self.reconstruction.origin,
            periodic=False,
            name="grey",
            metadata={**self.reconstruction.metadata, "window": [float(lo), float(hi)]},
        )


def _window(attenuation: dict) -> tuple[float, float]:
    values = list(attenuation.values())
    lo, hi = min(values), max(values)
    pad = 0.25 * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return lo - pad, hi + pad


def _image(volume_zyx, grid: Grid, tomograph: Tomograph, info: dict) -> VoxelImage:
    return VoxelImage(
        np.asarray(_from_zyx(np.asarray(volume_zyx), tomograph.axis), dtype=np.float64),
        spacing=tuple(np.asarray(grid.spacing, float)),
        origin=tuple(grid.origin),
        periodic=False,
        name="attenuation",
        metadata={"tomograph": tomograph.to_dict(), "reconstruction": info},
    )


def _reconstruct(tj, scan, tomograph: Tomograph, options: dict):
    kwargs = {
        "iterations": tomograph.iterations,
        "tv_weight": tomograph.tv_weight,
        "nonnegative": tomograph.nonnegative,
    }
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    kwargs.update(options)
    result = tj.reconstruct(scan, tomograph.method, **kwargs)
    info = _plain(result.info)
    info["method"] = str(getattr(result, "method", tomograph.method))
    return np.asarray(result.volume), info


def scan(
    structure,
    tomograph: Tomograph | None = None,
    *,
    deformation=None,
    shape=None,
    voxel_size=None,
    grid: Grid | None = None,
    seed=None,
    reconstruct: bool = True,
) -> VirtualScan:
    """A virtual scan of a structure (a realization or a voxel image of phases), in its
    reference configuration or deformed by ``deformation``: projected by the
    ``tomograph``, recorded with the noise drawn from ``seed`` and reconstructed (unless
    ``reconstruct`` is false: the reconstruction is then the truth's grid of zeros) on
    ``grid``, or the box of the structure cut into ``shape`` voxels (or voxels of
    ``voxel_size``)."""
    tj = _tomojax()
    tomograph = Tomograph() if tomograph is None else tomograph
    grid = image_grid(structure, shape=shape, voxel_size=voxel_size, grid=grid)
    o = tomograph.oversampling
    box = Domain(grid.domain.size, grid.domain.origin, periodic=False)
    fine = Grid(domain=box, shape=tuple(o * n for n in grid.shape))
    imaging = Imaging(levels=tomograph.attenuation, supersampling=tomograph.supersampling)
    mu = render(structure, imaging=imaging, deformation=deformation, grid=fine).data
    tgrid = _tj_grid(tj, grid, tomograph.axis)
    fine_tgrid = _tj_grid(tj, fine, tomograph.axis)
    setup = _setup(tj, tomograph, grid, tgrid)
    transmission = _project(tj, tomograph, setup, tgrid, fine_tgrid, _to_zyx(mu, tomograph.axis))
    lines = _measure(transmission, tomograph.photons, np.random.default_rng(seed))
    geometry = _make(tj, tomograph, tgrid, setup, tomograph.angles)
    data = tj.Scan(lines.astype(np.float32), geometry)
    coarse = mu.reshape(grid.shape[0], o, grid.shape[1], o, grid.shape[2], o).mean(axis=(1, 3, 5))
    truth = VoxelImage(
        coarse,
        spacing=tuple(np.asarray(grid.spacing, float)),
        origin=tuple(grid.origin),
        periodic=False,
        name="attenuation",
        metadata={"tomograph": tomograph.to_dict()},
    )
    if reconstruct:
        volume, info = _reconstruct(tj, data, tomograph, {})
        image = _image(volume, grid, tomograph, info)
    else:
        info = {}
        image = _image(np.zeros(tgrid.shape, np.float32), grid, tomograph, info)
    return VirtualScan(
        reconstruction=image, truth=truth, scan=data, tomograph=tomograph, grid=grid, info=info
    )


__all__ = ["GEOMETRIES", "Tomograph", "VirtualScan", "scan"]
