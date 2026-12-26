"""Cracks found in the image of a wall and measured: where they are, how long, how open and
which way they run, their density, the stiffness that they cost, and the model of cracked
media of morphoGen that has their sizes and directions.

**Finding them.** A crack narrower than a voxel still darkens the voxels that it crosses: in
the sheet of a wall (:meth:`morphogen.analysis.wall_scans.StraightenedWall.sheet`, 1 where the metal
is sound) it is a faint dark line, lost in the noise point by point but not along its length.
:func:`find_cracks` filters the sheet by lines of every direction: across the line, a narrow
Gaussian (of deviation ``width``) less a wide one (``wide``), which sees a dark line and
neither a uniform shade nor a slope; along it, the mean over the length ``along``. The
response of a line of missing metal of opening ``w`` seen through a blur of deviation ``b``
is, on the line::

    r = w [1 / sqrt(2 pi (width² + b²)) - 1 / sqrt(2 pi (wide² + b²))]

Each crack is traced from its strongest point, on both sides along the ridge of the
response, until the response falls to half of what it is along the crack. A mean over a
length passes through the half of its value where the line ends, so that the length found
is that of the crack, whatever the length of the filter and the threshold that let it
in; of a crack that closes slowly at its tips, the length is that of its open part. What
is left is searched again until nothing stands above ``threshold`` times the noise, the
noise being the robust deviation (from the median absolute deviation) of the response in
each direction. The same search for bright lines, which no crack makes, counts the false
ones (:func:`false_cracks`).

**The opening** is measured apart from the filter: the metal missing across the line,
``integral of (1 - g) dx``, which no blur changes, over ``1 - air`` (``air`` the grey level of
an empty voxel in the sheet). Of a crack that crosses only a part of the depths averaged in
the sheet, it is the mean opening over those depths.

**What they cost.** The cracks of a thin wall, through its thickness, are cracks of the
plane, of half-lengths ``a_k`` and normals ``n_k`` in the area ``A``. Dry and not
interacting, they add to the compliance of a plate of modulus ``E0`` (Kachanov 1992)::

    e_ij = (pi / E0) (s_ik c_kj + c_ik s_kj),     c = (1/A) sum_k a_k² n_k n_k

so that the plate is orthotropic along the axes of ``c`` whatever the directions of the
cracks, ``E0 / E(n) = 1 + 2 pi n.c.n``, ``E0 / G = 2 (1 + nu) + 2 pi rho`` with ``rho = trace
c`` the density, and the ratio ``nu / E`` is left as it was. :meth:`CrackMap.stiffness` solves
the map itself with its interactions, in plane stress: the shielding of cracks side by
side stiffens the wall above this estimate, the amplification between cracks end to end
softens it below. The ratio ``E / E0`` of a plate with holes or cracks does not depend on
its Poisson's ratio (Cherkaev, Lurie & Milton 1992), so that one solution serves plane
stress and plane strain (``E0 / (1 - nu²)`` in place of ``E0``).

Kachanov, M. (1992). Effective elastic properties of cracked solids: critical review of some
basic concepts. Appl. Mech. Rev. 45, 304-335. Cherkaev, A. V., Lurie, K. A., Milton, G. W.
(1992). Invariant properties of the stress in plane elasticity and equivalence classes of
composites. Proc. R. Soc. Lond. A 438, 519-529.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

#: The deviation of a normal law over its median absolute deviation
MAD = 1.4826


@dataclass
class CrackMap:
    """The cracks of a flat window of a wall (:func:`find_cracks`), or cracks given one by
    one: ``ends``, the two ends of each, ``(n, 2, 2)``, along the wall and up it; ``area``,
    the area searched; ``size`` the window that holds it (its length along the wall and its
    height) and ``origin`` its lower corner; ``openings`` the mean opening of each (NaN when
    unknown); ``contrast`` its response over the noise; ``noise``, the deviation of the
    response."""

    ends: np.ndarray
    area: float
    size: tuple[float, float]
    openings: np.ndarray | None = None
    contrast: np.ndarray | None = None
    noise: float = math.nan
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        self.ends = np.asarray(self.ends, dtype=float).reshape(-1, 2, 2)
        if not (math.isfinite(self.area) and self.area > 0):
            raise ValueError(f"CrackMap: the area must be positive, got {self.area!r}")
        for name in ("openings", "contrast"):
            values = getattr(self, name)
            values = np.full(len(self.ends), np.nan) if values is None else values
            setattr(self, name, np.asarray(values, dtype=float).reshape(len(self.ends)))

    def __len__(self) -> int:
        return len(self.ends)

    def __repr__(self) -> str:
        return (f"CrackMap({len(self)} cracks in {self.area:g}, density {self.density:.3g}, "
                f"mean length {self.lengths.mean() if len(self) else 0:.3g})")  # fmt: skip

    @property
    def centres(self) -> np.ndarray:
        return self.ends.mean(axis=1)

    @property
    def lengths(self) -> np.ndarray:
        """The lengths of the cracks (``2 a``), from end to end."""
        return np.hypot(*(self.ends[:, 1] - self.ends[:, 0]).T)

    @property
    def angles(self) -> np.ndarray:
        """The angles of the cracks from the vertical (the direction up the wall), degrees,
        in (-90, 90], positive when their tops lean towards the end of the path."""
        d = self.ends[:, 1] - self.ends[:, 0]
        d = d * np.where((d[:, 1] < 0) | ((d[:, 1] == 0) & (d[:, 0] < 0)), -1.0, 1.0)[:, None]
        return np.degrees(np.arctan2(d[:, 0], d[:, 1]))

    @property
    def normals(self) -> np.ndarray:
        """The unit normals of the cracks in the sheet, towards the end of the path."""
        t = np.radians(self.angles)
        return np.column_stack([np.cos(t), -np.sin(t)])

    @property
    def number_density(self) -> float:
        """The number of cracks per unit area."""
        return len(self) / self.area

    @property
    def p21(self) -> float:
        """The length of the cracks per unit area of the wall, which is also, for cracks
        through its thickness, their area (of one face) per unit volume, P32."""
        return float(self.lengths.sum() / self.area)

    @property
    def density(self) -> float:
        """The crack density of the plane, ``sum a² / A``."""
        return float(np.sum(self.lengths**2) / 4.0 / self.area)

    @property
    def tensor(self) -> np.ndarray:
        """The crack density tensor of the plane, ``sum a² n n / A``."""
        n = self.normals
        return np.einsum("k,ki,kj->ij", self.lengths**2 / 4.0, n, n) / self.area

    def moduli(self, poisson_ratio: float = 0.3) -> dict[str, float]:
        """The moduli of the cracked wall over those of the sound one, the cracks not
        interacting: ``young_along`` and ``young_up`` (along the path and up the wall),
        ``shear`` (in the wall)."""
        c = self.tensor
        rho = float(np.trace(c))
        return {
            "young_along": 1.0 / (1.0 + 2.0 * math.pi * float(c[0, 0])),
            "young_up": 1.0 / (1.0 + 2.0 * math.pi * float(c[1, 1])),
            "shear": 1.0 / (1.0 + math.pi * rho / (1.0 + float(poisson_ratio))),
        }

    def select(self, keep) -> CrackMap:
        """The map with a part of its cracks (a mask or indices)."""
        return CrackMap(self.ends[keep], self.area, self.size, self.openings[keep],
                        self.contrast[keep], self.noise, self.origin)  # fmt: skip

    def stretched(self, factor: float) -> CrackMap:
        """The same cracks with their lengths times ``factor`` about their middles: 1.24 turns
        the lengths found of cracks that close as ellipses into those of their tips
        (:func:`opening_profile`), their mean openings then ``1 / factor`` times smaller."""
        middle = self.centres[:, None]
        factor = float(factor)
        return CrackMap(middle + factor * (self.ends - middle), self.area, self.size,
                        self.openings / factor, self.contrast, self.noise, self.origin)  # fmt: skip

    def image(self, spacing) -> np.ndarray:
        """The sheet with its cracks one pixel wide: a boolean image ``(along, up)`` of pixels
        of size ``spacing`` (one, or two), True on the cracks, each a path of pixels that
        share sides, so that nothing holds across it. Half a pixel is left out at each end, so
        that a crack is as long in pixels, on average over its places on the grid, as it is.
        The parts of the cracks outside the window are left out."""
        spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (2,))
        shape = tuple(max(1, round(s / h)) for s, h in zip(self.size, spacing, strict=True))
        out = np.zeros(shape, dtype=bool)
        for a, b in (self.ends - np.asarray(self.origin)) / spacing:
            d = b - a
            trim = 0.5 / max(float(np.abs(d).max()), 1.0)  # half a pixel along the grid
            a, d = a + trim * d, (1.0 - 2.0 * trim) * d
            b = a + d
            # the parameters at which the segment crosses the lines of the pixels
            cuts = [0.0, 1.0]
            for k in (0, 1):
                if d[k] != 0:
                    lo, hi = sorted((a[k], b[k]))
                    cuts.extend((np.arange(math.ceil(lo), math.floor(hi) + 1) - a[k]) / d[k])
            t = np.unique(np.clip(cuts, 0.0, 1.0))
            i = np.floor(a + 0.5 * (t[:-1] + t[1:])[:, None] * d).astype(int)
            corner = np.flatnonzero(np.all(i[1:] != i[:-1], axis=1))  # through a corner
            i = np.concatenate([i, np.column_stack([i[corner + 1, 0], i[corner, 1]])])
            ok = np.all((i >= 0) & (i < shape), axis=1)
            out[tuple(i[ok].T)] = True
        return out

    def stiffness(self, spacing: float | None = None, *, poisson_ratio: float = 0.3,
                  thickness: float | None = None, depths=None,
                  tol: float = 1e-4) -> dict[str, float]:  # fmt: skip
        """The moduli of the cracked wall over those of the sound one (the keys of
        :meth:`moduli`), the cracks as they lie, with their interactions: the window
        repeated in its plane, solved by
        :func:`~morphogen.homogenization.apparent.homogenize` (FFT) on the :meth:`image` of
        the cracks at about ``spacing`` (a twentieth of their mean length by default; the
        numbers of pixels are the next ones that the Fourier transforms take fast).

        The cracks run through the wall (plane stress) unless ``thickness``, that of the
        wall, and ``depths`` are given: the depth of all the cracks, in the middle of the
        wall, or the two limits of each, ``(cracks, 2)``, from the middle of the wall
        (:func:`crack_limits`). Each crack is then a rectangle in a plate with free faces,
        solved in three dimensions, its limits on the nearest layers of twice ``spacing``:
        cracks that do not reach the faces cost much less.

        A crack drawn one pixel wide is a slot, more compliant than a crack by a share in
        proportion to the pixel (at a twentieth of its length, 4 % in tension and 25 % in
        shear). The compliances are therefore solved at ``spacing`` and at twice that, and
        extrapolated to pixels of no width: within 1 % and 7 % of the exact ones of a row of
        cracks in line at the default spacing. Ligaments of a few pixels between the tips of
        two cracks are drawn too long or too short by a pixel: a finer spacing tells whether
        they matter."""
        nu = float(poisson_ratio)
        if (thickness is None) != (depths is None):
            raise ValueError(
                "stiffness: the depths of the cracks go with the thickness of the wall"
            )
        if not len(self):
            return {"young_along": 1.0, "young_up": 1.0, "shear": 1.0}
        h = float(self.lengths.mean()) / 20.0 if spacing is None else float(spacing)
        if depths is not None:
            limits = np.asarray(depths, dtype=float)
            limits = limits[..., None] * [-0.5, 0.5] if limits.ndim < 2 else limits
            limits = np.broadcast_to(limits, (len(self), 2))
            if not np.all(limits[:, 0] < limits[:, 1]):
                raise ValueError("stiffness: the limits of a crack in increasing order")
            n = max(3, round(float(thickness) / (2.0 * h)))  # the layers of the coarse grid
            # the limits on its layers, the same on both grids: nearest, at least one layer
            edges = limits / float(thickness) * n + 0.5 * n
            low = np.clip(np.round(edges[:, 0]), 0, n - 1)
            high = np.clip(np.maximum(np.round(edges[:, 1]), low + 1), 1, n)
            limits = (np.column_stack([low, high]) / n - 0.5) * float(thickness)
            s = 2.0 * self._plate(h, nu, tol, float(thickness), limits, 2 * n)
            s = s - self._plate(2.0 * h, nu, tol, float(thickness), limits, n)
            shear = 2.0 * (1.0 + nu) / float(s[2, 2])
        else:
            s = 2.0 * self._compliance(h, tol) - self._compliance(2.0 * h, tol)
            # the compliance added by the cracks is that of any Poisson's ratio
            shear = 2.0 * (1.0 + nu) / (2.0 * nu + float(s[2, 2]))
        return {"young_along": 1.0 / float(s[0, 0]), "young_up": 1.0 / float(s[1, 1]),
                "shear": shear}  # fmt: skip

    def _grid(self, spacing: float) -> tuple[list[int], list[float]]:
        """The numbers of pixels of the window, fast to transform, and their sizes."""
        from scipy.fft import next_fast_len

        shape = [next_fast_len(max(1, math.ceil(s / spacing)), real=True) for s in self.size]
        return shape, [s / n for s, n in zip(self.size, shape, strict=True)]

    def _compliance(self, spacing: float, tol: float) -> np.ndarray:
        """The compliance in plane stress of the image of the cracks, for a metal of Young's
        modulus 1 and Poisson's ratio 0: a layer of voxels in plane strain, which is then in
        plane stress too."""
        from morphogen.homogenization.apparent import homogenize
        from morphogen.homogenization.materials import VOID, Material
        from morphogen.image import VoxelImage

        _, h = self._grid(spacing)
        image = VoxelImage((~self.image(h)).astype(np.uint8)[:, :, None], (*h, min(h)))
        materials = {0: VOID, 1: Material(young=1.0, poisson=0.0)}
        result = homogenize(image, materials, properties=("stiffness",), solver="fft", tol=tol)
        plane = np.ix_([0, 1, 5], [0, 1, 5])  # 11, 22 and 12 of Voigt's order
        return np.linalg.inv(np.asarray(result["stiffness.periodic"]["tensor"])[plane])

    def _plate(self, spacing: float, nu: float, tol: float, thickness: float, limits,
               n: int) -> np.ndarray:  # fmt: skip
        """The compliance in its plane of a plate with free faces, ``n`` layers of voxels,
        each crack drawn in those whose middles its ``limits`` hold, for a metal of Young's
        modulus 1; layers of air between the plate and its copy."""
        from scipy.fft import next_fast_len

        from morphogen.homogenization.apparent import homogenize
        from morphogen.homogenization.materials import VOID, Material
        from morphogen.image import VoxelImage

        shape, h = self._grid(spacing)
        dz = thickness / n
        z = (np.arange(n) + 0.5) * dz - 0.5 * thickness
        total = next_fast_len(n + 2, real=True)
        metal = np.zeros((*shape, total), dtype=np.uint8)
        metal[:, :, :n] = 1
        for i, (low, high) in enumerate(limits):
            cut = np.flatnonzero((z > low) & (z < high))
            if len(cut):
                metal[:, :, cut[0] : cut[-1] + 1][self.select([i]).image(h)] = 0
        materials = {0: VOID, 1: Material(young=1.0, poisson=nu)}
        result = homogenize(VoxelImage(metal, (*h, dz)), materials, properties=("stiffness",),
                            solver="fft", tol=tol)  # fmt: skip
        plane = np.ix_([0, 1, 5], [0, 1, 5])
        c = np.asarray(result["stiffness.periodic"]["tensor"])[plane] * total / n
        return np.linalg.inv(c)

    def model(self, *, law: str = "lognormal", orientation: str | None = "von_mises_fisher",
              **options):  # fmt: skip
        """The model :class:`~morphogen.models.cracks.Cracks` of these cracks in a thick
        deposit: flat discs whose diameters follow the ``law`` fitted to the lengths
        (``lognormal``, ``gamma``, ``constant`` or ``discrete``: the lengths themselves), whose
        normals follow the law of :func:`morphogen.orientations.fit_orientation` fitted to
        those of the traces (None: isotropic), of the same area of cracks per unit volume
        (:attr:`p21`), of the aspect ratio of the mean opening to the mean length. The axes
        of the model: x along the wall, y through it, z up. The ``options`` are those of the
        model, which override these."""
        from morphogen.distributions import Constant, Discrete, Gamma, LogNormal
        from morphogen.models.cracks import Cracks
        from morphogen.orientations import fit_orientation

        if not len(self):
            raise ValueError("CrackMap.model: no crack in the map")
        x = self.lengths
        mean, std = float(x.mean()), float(x.std())
        if law == "constant" or std < 1e-9 * mean:
            diameter = Constant(mean)
        elif law == "lognormal":
            diameter = LogNormal(mean, std)
        elif law == "gamma":
            diameter = Gamma(mean, std)
        elif law == "discrete":
            diameter = Discrete(tuple(x), tuple(np.ones(len(x))))
        else:
            raise ValueError(f"CrackMap.model: law one of lognormal, gamma, constant, discrete, "
                             f"got {law!r}")  # fmt: skip
        given = {"shape": "disc", "diameter": diameter, "p32": self.p21}
        if np.any(np.isfinite(self.openings)):
            given["aspect_ratio"] = float(np.clip(np.nanmean(self.openings) / mean, 1e-4, 0.2))
        if orientation is not None:
            n = self.normals
            normals = np.column_stack([n[:, 0], np.zeros(len(n)), n[:, 1]])
            given["normals"] = fit_orientation(normals, orientation).law
        return Cracks(**{**given, **options})


def _line_kernel(angle: float, width, wide, along, spacing) -> np.ndarray:
    """The filter of the lines at ``angle`` from the vertical: across them, a Gaussian of
    deviation ``width`` less one of deviation ``wide``, along them the mean over ``along``. Its
    sum is zero and that of its narrow part one."""
    reach = np.hypot(4.0 * wide, 0.5 * along)
    n = [math.ceil(reach / s) for s in spacing]
    x, z = np.meshgrid(*(s * np.arange(-m, m + 1) for m, s in zip(n, spacing, strict=True)),
                       indexing="ij")  # fmt: skip
    c, s = math.cos(angle), math.sin(angle)
    across, up = x * c - z * s, x * s + z * c
    soft = 0.5 * min(spacing)  # the ends of the mean, shared by the pixels they cut
    window = np.clip((0.5 * along + soft - np.abs(up)) / (2 * soft), 0.0, 1.0)
    narrow = np.exp(-0.5 * (across / width) ** 2) * window
    broad = np.exp(-0.5 * (across / wide) ** 2) * window
    return narrow / narrow.sum() - broad / broad.sum()


def line_response(sheet, spacing, *, width: float, wide: float, along: float, angles,
                  closed: bool = False, inside: float = 0.9):  # fmt: skip
    """The response of a sheet to dark lines of each of the ``angles`` (radians from the
    vertical): ``(responses, valid)``, the first ``(n_angles, along, up)``, positive on dark
    lines, the second the points whose filters have at least the share ``inside`` of their
    weight in the wall."""
    g = np.asarray(sheet, dtype=float)
    ok = np.isfinite(g)
    level = float(np.median(g[ok])) if ok.any() else 1.0
    hole = np.where(ok, level - g, 0.0)
    pad = math.ceil(np.hypot(4.0 * wide, 0.5 * along) / spacing[0])
    pad = min(pad, g.shape[0]) if closed else 0

    def wrapped(a):
        return np.concatenate([a[len(a) - pad :], a, a[:pad]]) if pad else a

    hole, share = wrapped(hole), wrapped(ok.astype(float))
    out = np.empty((len(angles), *g.shape), dtype=np.float32)
    valid = ok.copy()
    for m, angle in enumerate(angles):
        k = _line_kernel(angle, width, wide, along, spacing)[::-1, ::-1]
        r = fftconvolve(hole, k, mode="same")
        seen = fftconvolve(share, np.abs(k) / np.abs(k).sum(), mode="same")
        cut = slice(pad, pad + g.shape[0])
        out[m] = r[cut]
        valid &= seen[cut] >= inside
    out[:, ~valid] = 0.0
    return out, valid


def _trace(best, turn, angles, start, spacing, closed: bool, along: float):
    """The ridge of a response from one of its points, on both sides, until it falls to half
    of its median along the crack: the points and their responses, in order."""
    ns, nz = best.shape
    step = min(spacing)
    sides = []
    first = angles[turn[start]]
    peak = float(best[start])
    near = max(1, round(0.5 * along / step))
    for sense in (1.0, -1.0):
        x = np.array([start[0] * spacing[0], start[1] * spacing[1]])
        angle, points, values = first, [], []
        while True:
            ahead = sense * step * np.array([math.sin(angle), math.cos(angle)])
            across = step * np.array([math.cos(angle), -math.sin(angle)])
            options = []
            for q in (0.0, -1.0, 1.0):
                y = x + ahead + q * across
                i, j = round(y[0] / spacing[0]), round(y[1] / spacing[1])
                i = i % ns if closed else i
                if 0 <= i < ns and 0 <= j < nz:
                    options.append((float(best[i, j]) * (1.0 - 0.02 * abs(q)), q, i, j))
            if not options:
                break
            value, q, i, j = max(options)
            level = float(np.median(values[:near])) if len(values) >= near else peak
            if value < 0.5 * min(level, peak):
                break
            x = x + ahead + 0.5 * q * across
            points.append(x)
            values.append(value)
            new = angles[turn[i, j]]
            change = (new - angle + 0.5 * math.pi) % math.pi - 0.5 * math.pi
            angle += np.clip(change, -0.2, 0.2)
            if len(points) > 4 * (ns + nz):
                break
        sides.append((points, values))
    (up, vu), (down, vd) = sides
    origin = np.array([start[0] * spacing[0], start[1] * spacing[1]])
    return np.array([*down[::-1], origin, *up]), np.array([*vd[::-1], peak, *vu])


def _missing(hole, a, along, at, spacing, closed: bool, half: float) -> np.ndarray:
    """The metal missing across a line through ``a`` of direction ``along`` at the distances
    ``at`` from it: the integral of ``hole`` within ``half`` of the line, less the mean of the
    bands beside (from ``half`` to twice that)."""
    step = 0.5 * min(spacing)
    x = np.arange(-2.0 * half, 2.0 * half + 0.5 * step, step)
    p = a + at[:, None, None] * along + x[None, :, None] * np.array([along[1], -along[0]])
    p = np.moveaxis(p / np.asarray(spacing), -1, 0)
    g = ndimage.map_coordinates(hole, p, order=1, cval=np.nan,
                                mode="grid-wrap" if closed else "constant")  # fmt: skip
    core = np.abs(x) <= half
    return (g[:, core] - g[:, ~core].mean(axis=1, keepdims=True)).sum(axis=1) * step


def _opening(hole, ends, spacing, closed: bool, half: float) -> float:
    """The mean of the metal missing across a crack, over the middle 80 % of its length."""
    d = ends[1] - ends[0]
    length = float(np.hypot(*d))
    if length <= 0:
        return math.nan
    at = np.arange(0.1 * length, 0.9 * length + 0.5 * min(spacing), 0.5 * min(spacing))
    across = _missing(hole, ends[0], d / length, at, spacing, closed, half)
    across = across[np.isfinite(across)]
    return float(across.mean()) if len(across) else math.nan


def opening_profile(sheet, spacing, cracks: CrackMap, *, positions=None, wide: float | None = None,
                    air: float = 0.0, closed: bool = False):  # fmt: skip
    """The shape of the opening of the cracks along their length, on average: ``(u, w)``, the
    positions from their middles over their half-lengths (from -1.5 to 1.5 by default) and
    there the opening over the mean of the middle 80 % of the crack, averaged over the
    cracks by their openings.

    Of cracks of constant opening it is 1 up to ``|u| = 1`` and nothing beyond; of cracks
    that close as ellipses, as those of a loaded elastic solid, whose opening falls to half
    at 0.87 of their true half-length, it is rounded, and ends near ``|u| = 1.15``: their
    lengths are then 1.15 times those found by an exact half level, and 1.24 times those of
    :func:`find_cracks`, which averages along the line (checked on drawn cracks)."""
    g = np.asarray(sheet, dtype=float)
    spacing = tuple(float(s) for s in np.broadcast_to(np.asarray(spacing, dtype=float), (2,)))
    u = np.linspace(-1.5, 1.5, 61) if positions is None else np.asarray(positions, dtype=float)
    half = 0.5 * (6.0 * min(spacing) if wide is None else float(wide))
    hole = np.nanmedian(g) - g
    total, weight = np.zeros(len(u)), np.zeros(len(u))
    for (a, b), w in zip(cracks.ends, cracks.openings, strict=True):
        if not (math.isfinite(w) and w > 0):
            continue
        d = 0.5 * (b - a)
        r = float(np.hypot(*d))
        across = _missing(hole, 0.5 * (a + b), d / r, u * r, spacing, closed, half) / (1.0 - air)
        ok = np.isfinite(across)
        total[ok] += across[ok]
        weight[ok] += w
    with np.errstate(invalid="ignore", divide="ignore"):
        return u, total / weight


def openings_through(wall, cracks: CrackMap, *, step: float = 0.2, reach: float | None = None,
                     flatten: float | None = None, wide: float | None = None):  # fmt: skip
    """The openings of the cracks through the thickness of a wall: ``(x, w)``, the distances
    from the path (every ``step``, up to ``reach`` on each side, by default the window of the
    scan) and the mean opening of each crack in the layer ``step`` thick there,
    ``(cracks, x)``, NaN where the layer is not seen.

    ``wall``: the :class:`~morphogen.analysis.wall_scans.StraightenedWall` in whose
    :meth:`~morphogen.analysis.wall_scans.StraightenedWall.sheet` the cracks were found, their
    positions those of the wall; ``flatten`` and ``wide``: as for the sheet and for
    :func:`find_cracks`."""
    ds, _, dz = wall.spacing
    reach = float(min(-wall.across[0], wall.across[-1])) if reach is None else float(reach)
    n = math.floor((reach - 0.5 * step) / step + 1e-9)
    if n < 1:
        raise ValueError("openings_through: a reach of more than a step and a half")
    x = step * np.arange(-n, n + 1)
    half = 0.5 * (6.0 * min(ds, dz) if wide is None else float(wide))
    ends = cracks.ends - np.array([wall.along[0], wall.up[0]])
    out = np.full((len(cracks), len(x)), np.nan)
    for k, at in enumerate(x):
        grey = wall.sheet(band=(at - 0.5 * step, at + 0.5 * step), flatten=flatten)
        hole = (1.0 if flatten else float(np.nanmedian(grey))) - grey
        for i, e in enumerate(ends):
            out[i, k] = _opening(hole, e, (ds, dz), wall.closed, half)
    return x, out


def crack_limits(x, openings, *, low=None, high=None, middle: float = 0.6) -> np.ndarray:
    """The limits of cracks through the thickness of a wall, ``(cracks, 2)``: where their
    ``openings`` at the distances ``x`` from the path (:func:`openings_through`) fall to half of
    their mean over the ``middle`` of the wall (mm), on each side of it; ``low`` and ``high``:
    the faces of the wall, where a crack still open runs out (by default the ends of ``x``).

    As along its length, a crack that closes as an ellipse ends beyond that."""
    x = np.asarray(x, dtype=float)
    w = np.nan_to_num(np.asarray(openings, dtype=float)).reshape(-1, len(x))
    step = float(x[1] - x[0])
    near = np.flatnonzero(np.abs(x) <= 0.5 * float(middle) + 1e-9)
    low = float(x[0] - 0.5 * step) if low is None else float(low)
    high = float(x[-1] + 0.5 * step) if high is None else float(high)
    out = np.empty((len(w), 2))
    for i, q in enumerate(w):
        half = 0.5 * float(q[near].mean())
        for side, sense, face in ((0, -1, low), (1, 1, high)):
            k = near[0] if sense < 0 else near[-1]
            while (
                0 <= k + sense < len(x)
                and q[k + sense] > half
                and x[k + sense] * sense < face * sense
            ):
                k += sense
            if not 0 <= k + sense < len(x) or x[k + sense] * sense >= face * sense:
                out[i, side] = face
                continue
            a, b = q[k], q[k + sense]
            part = (a - half) / (a - b) if a > b else 0.5
            out[i, side] = x[k] + sense * step * float(np.clip(part, 0.0, 1.0))
    return out


def find_cracks(sheet, spacing, *, width: float | None = None, wide: float | None = None,
                along: float = 1.0, lean: float = 60.0, turns: int = 13, threshold: float = 5.0,
                shortest: float | None = None, air: float = 0.0, closed: bool = False,
                margin: float = 0.0, dark: bool = True, skip=None) -> CrackMap:  # fmt: skip
    """The cracks of a sheet, found as dark lines and measured (see the module).

    ``sheet``: the grey levels of the wall over those of the sound metal, ``(along, up)``, NaN
    outside of the wall; ``spacing``: the distances between its points along and up;
    ``width``, ``wide``: the deviations of the two Gaussians across the lines (one and six
    times the spacing by default); ``along``: the length averaged along the lines, below
    which the ends of a crack are not told apart; ``lean``: the largest angle of the lines
    from the vertical, degrees (90 for every direction), sought at ``turns`` angles;
    ``threshold``: the least response of a crack over the noise; ``shortest``: the least
    length kept (``along`` by default); ``air``: the grey level of the air in the sheet;
    ``closed``: the wall closes on itself along its path; ``margin``: the distance from the
    edges of the wall left out of the search beyond that of the filter; ``dark``: False to
    look for bright lines; ``skip``: the points of the sheet (a mask) left out of the search,
    of its area and of the noise, but not of the filters.
    """
    g = np.asarray(sheet, dtype=float)
    if g.ndim != 2:
        raise ValueError("find_cracks: the sheet must be an image of two axes")
    spacing = tuple(float(s) for s in np.broadcast_to(np.asarray(spacing, dtype=float), (2,)))
    width = min(spacing) if width is None else float(width)
    wide = 6.0 * width if wide is None else float(wide)
    if not 0 < width < wide:
        raise ValueError("find_cracks: width must be positive and smaller than wide")
    if not (along > 0 and 0 < lean <= 90 and turns >= 1 and threshold > 0):
        raise ValueError("find_cracks: along, lean, turns and threshold must be positive, lean "
                         "at most 90")  # fmt: skip
    shortest = along if shortest is None else float(shortest)
    if lean >= 90:
        angles = -0.5 * math.pi + math.pi * np.arange(turns) / turns
    else:
        angles = np.radians(np.linspace(-lean, lean, turns)) if turns > 1 else np.zeros(1)
    if not dark:
        g = 2.0 * np.nanmedian(g) - g
    responses, valid = line_response(g, spacing, width=width, wide=wide, along=along,
                                     angles=angles, closed=closed)  # fmt: skip
    if skip is not None:
        valid = valid & ~np.asarray(skip, dtype=bool)
        responses[:, ~valid] = 0.0
    if margin > 0:
        shell = np.pad(valid, 1, mode="wrap" if closed else "constant")
        shell[:, [0, -1]] = False
        valid = valid & (ndimage.distance_transform_edt(shell, sampling=spacing)[1:-1, 1:-1]
                         > margin)  # fmt: skip
        responses[:, ~valid] = 0.0
    area = float(valid.sum()) * spacing[0] * spacing[1]
    if not valid.any():
        raise ValueError("find_cracks: no point of the sheet is far enough from its edges")
    box = [np.flatnonzero(valid.any(axis=1 - k)) for k in (0, 1)]
    origin = tuple(float((b[0] - 0.5) * s) for b, s in zip(box, spacing, strict=True))
    size = tuple(float((b[-1] - b[0] + 1) * s) for b, s in zip(box, spacing, strict=True))
    inside = responses[:, valid]
    middle = np.median(inside, axis=1, keepdims=True)
    noise = MAD * np.median(np.abs(inside - middle), axis=1)
    responses /= np.where(noise > 0, noise, np.inf)[:, None, None]
    turn = np.argmax(responses, axis=0)
    best = np.take_along_axis(responses, turn[None], axis=0)[0]
    hole = np.where(np.isfinite(g), np.nanmedian(g) - g, np.nan)
    free = np.where(valid, best, 0.0)
    ends, openings, contrast = [], [], []
    ns, nz = g.shape
    # the strongest point first; what a crack darkens is then taken out of the search
    order = np.argsort(free, axis=None)[::-1]
    order = order[: int(np.count_nonzero(free >= threshold))]
    reach = 3.0 * width + 0.5 * wide
    ball = [math.ceil(reach / s) for s in spacing]
    di, dj = np.meshgrid(*(np.arange(-m, m + 1) for m in ball), indexing="ij")
    disc = np.hypot(di * spacing[0], dj * spacing[1]) <= reach
    di, dj = di[disc], dj[disc]
    for flat in order:
        i, j = divmod(int(flat), nz)
        if free[i, j] < threshold:
            continue
        points, values = _trace(best, turn, angles, (i, j), spacing, closed, along)
        cells = np.rint(points / np.asarray(spacing)).astype(int)
        a = (cells[:, 0][:, None] + di).ravel()
        b = (cells[:, 1][:, None] + dj).ravel()
        a = a % ns if closed else a
        ok = (a >= 0) & (a < ns) & (b >= 0) & (b < nz)
        fresh = free[cells[:, 0] % ns if closed else np.clip(cells[:, 0], 0, ns - 1),
                     np.clip(cells[:, 1], 0, nz - 1)] > 0  # fmt: skip
        free[a[ok], b[ok]] = 0.0
        # only the part of the ridge that no crack found before holds
        k = int(np.argmin(np.abs(points - np.array([i * spacing[0], j * spacing[1]])).sum(axis=1)))
        lo, hi = k, k
        while lo > 0 and fresh[lo - 1]:
            lo -= 1
        while hi < len(points) - 1 and fresh[hi + 1]:
            hi += 1
        pair = np.array([points[lo], points[hi]])
        if np.hypot(*(pair[1] - pair[0])) < shortest:
            continue
        ends.append(pair)
        contrast.append(float(np.median(values[lo : hi + 1])))
        openings.append(_opening(hole, pair, spacing, closed, 0.5 * wide) / (1.0 - air))
    return CrackMap(np.array(ends).reshape(-1, 2, 2), area, size, np.array(openings),
                    np.array(contrast), float(np.median(noise)), origin)  # fmt: skip


def false_cracks(sheet, spacing, cracks: CrackMap | None = None, **options) -> CrackMap:
    """The bright lines found by the same search (the ``options`` of :func:`find_cracks`): as
    many false cracks per unit area are to be expected among the dark ones, where the noise
    is as likely bright as dark. The flanks of a dark line are bright once the filter has
    taken out the mean about it: the surroundings of the ``cracks`` found are given the grey
    level of sound metal and left out of the search."""
    g = np.array(sheet, dtype=float)
    spacing = tuple(float(s) for s in np.broadcast_to(np.asarray(spacing, dtype=float), (2,)))
    level = float(np.nanmedian(g))
    skip = np.zeros(g.shape, dtype=bool)
    if cracks is not None and len(cracks):
        width = options.get("width") or min(spacing)
        reach = 2.0 * (options.get("wide") or 6.0 * width)
        for a, b in cracks.ends:
            length = float(np.hypot(*(b - a)))
            d = (b - a) / length
            low = np.floor((np.minimum(a, b) - reach) / spacing).astype(int)
            high = np.ceil((np.maximum(a, b) + reach) / spacing).astype(int) + 1
            i, j = (np.arange(max(lo, 0), min(hi, n)) for lo, hi, n in
                    zip(low, high, g.shape, strict=True))  # fmt: skip
            x, z = np.meshgrid(i * spacing[0], j * spacing[1], indexing="ij")
            t = np.clip((x - a[0]) * d[0] + (z - a[1]) * d[1], 0.0, length)
            near = np.hypot(x - a[0] - t * d[0], z - a[1] - t * d[1]) <= reach
            skip[i[0] : i[-1] + 1, j[0] : j[-1] + 1] |= near
    g[skip & np.isfinite(g)] = level
    return find_cracks(g, spacing, **{**options, "dark": False, "skip": skip})
