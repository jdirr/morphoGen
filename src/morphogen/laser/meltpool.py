"""The melt pool of a laser track on a plate, in conduction and with a keyhole: its width,
its depth and its length, the absorption and the depth of the keyhole, and the metal that
overlapping tracks and layers leave unmelted (lack of fusion).

Units: lengths in millimetres, times in seconds, temperatures in degrees Celsius, powers in
watts (those of :mod:`morphogen.laser.heat`).

**In conduction** the beam heats the surface, and the pool is where the field of the moving
beam (:func:`~morphogen.laser.heat.moving_source`) passes the melting temperature. Such a
pool is about as deep as half its width at most.

**With a keyhole** the beam boils the metal, and the recoil of the vapour opens a cavity that
carries the heat down. Three relations close the model (theory notes §370):

* *the heat*: the absorbed power is spread evenly from the surface to the depth ``e`` of the
  keyhole, with the profile of the beam across it (``penetration`` of
  :func:`~morphogen.laser.heat.moving_source`). The pool is again an isotherm;
* *the absorption*: the light reflected by a wall of the cavity meets another one. The
  absorptivity of a conical cavity of depth ``e`` and radius ``r`` whose walls absorb ``α``
  is Gouffé's (1945), :func:`cavity_absorptivity`: ``α`` on a flat surface, near one in a
  deep keyhole;
* *the depth*: the keyhole deepens until its front wall is at the boiling temperature. The
  wall is taken at ``front`` radii ahead of the axis of the beam, and its temperature at half
  the depth of the keyhole. Where the flat surface does not boil there, there is no keyhole.

Two numbers are fitted, the absorptivity ``α`` of the flat surface and ``front``
(:func:`fit_melt_pools`): on the seven settings of the IN718 tracks of AM-Bench 2022
(:mod:`morphogen.validation.melt_pools`), ``front`` = 0.28. It moves little with the thermal
properties (0.27 to 0.31 over those tried). The absorptivity does not: a heat capacity larger
by a tenth is compensated by an absorptivity larger by about as much, and a fitted value
belongs with the properties it was fitted with (:data:`MELTS`).

The scaling law of Gan et al. (2021), linear in the keyhole number
(:func:`keyhole_number`, :func:`keyhole_aspect`), is given for comparison.

**What the model leaves out**: the flow of the liquid, the latent heat, the change of the
properties with the temperature, the powder, the fluctuations of the keyhole and the pores
they leave. Its pools are too short, by 14 to 54 % on the six tracks of IN625 whose length was
measured: read :attr:`MeltPool.length` as an order of magnitude.

**Lack of fusion.** Tracks at the distance ``H`` of one another, in layers of thickness
``L``, melt the whole volume when the pools of two neighbours still meet at the depth ``L``
(:func:`fusion_index`: for elliptic pools of width ``W`` and depth ``D``, ``(H/W)² + (L/D)²
<= 1``, the criterion of Tang et al. 2017). Short of it, :func:`unmelted_fraction` gives the
volume left between the tracks, and :func:`track_stack` its image. This volume is not empty: it
stays full of powder, about 64 % dense, so that the porosity it adds is about 0.36 times it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, least_squares

from morphogen.laser.heat import Beam, ThermalProperties, moving_source, moving_source_grid

#: The place of the front wall of the keyhole, in radii of the beam ahead of its axis: fitted
#: on the IN718 tracks of AM-Bench 2022 (:mod:`morphogen.validation.melt_pools`).
FRONT = 0.28
#: The slope and the threshold of the scaling law of Gan et al. (2021), ``e/r = 0.4 (Ke − 1.4)``.
GAN = (0.4, 1.4)
#: Delays of the integrals of the moving source.
NODES = 400


@dataclass(frozen=True)
class Melt:
    """An alloy as its melt pools see it: thermal properties, the melting and the boiling
    temperatures (°C), the absorptivity of its flat melt for a laser of about 1 µm, and
    where these values come from."""

    props: ThermalProperties
    melting: float
    boiling: float | None = None
    absorptivity: float | None = None
    sources: tuple[str, ...] = ()

    def __post_init__(self):
        if self.boiling is not None and not self.boiling > self.melting:
            raise ValueError("melt: the boiling temperature above the melting one")
        if self.absorptivity is not None and not 0 < self.absorptivity <= 1:
            raise ValueError("melt: absorptivity in (0, 1]")

    def beam(self, power: float, speed: float, radius: float, **options) -> Beam:
        """A beam on this alloy: its absorptivity that of the flat melt unless given."""
        if self.absorptivity is not None:
            options.setdefault("absorptivity", self.absorptivity)
        return Beam(power, speed, radius, **options)


_GAN = (
    "Z. Gan et al. (2021), Universal scaling laws of keyhole stability and porosity in 3D "
    "printing of metals, Nature Communications 12, 2379, doi:10.1038/s41467-021-22704-0: "
    "Supplementary Table 1 (the liquid; its liquidus as the melting temperature)"
)
_IN718 = (
    "liquid density and conductivity: S. M. Elahi et al. (2022), arXiv:2203.10370; heat "
    "capacity of the liquid: K. C. Mills (2002), as given by M. Khorasani et al. (2021), "
    "Int. J. Heat Mass Transf. 177, 121477, doi:10.1016/j.ijheatmasstransfer.2021.121477",
    "boiling: L. Fang et al. (2021), arXiv:2110.07108 (3120 K; 3038 and 3186 K in the two others)",
)


def _liquid(conductivity: float, density: float, heat_capacity: float) -> ThermalProperties:
    return ThermalProperties(conductivity, density, heat_capacity, convection=0.0)


#: Alloys whose melt pools can be computed: the constant properties are those of the liquid at
#: its melting point, the convention of Gan et al. (2021).
MELTS = {
    "IN718": Melt(
        _liquid(29.0, 7400.0, 720.0),
        1298.0,
        2847.0,
        0.39,
        (
            *_IN718,
            "melting: the middle of the solidus and the liquidus, the value of the "
            "challenges of AM-Bench 2022 (AMB2022-03)",
            "absorptivity: fitted on the tracks of AMB2022-03 (morphogen.validation.melt_pools)",
        ),
    ),
    "IN625": Melt(
        _liquid(29.0, 7400.0, 720.0),
        1320.0,
        2847.0,
        0.39,
        (
            "the values of IN718, but for the melting temperature: the middle of the melting "
            "range of the data sheets of alloy 625, 1290 to 1350 °C",
        ),
    ),
    "Ti-6Al-4V": Melt(_liquid(33.4, 3920.0, 830.0), 1659.85, 3286.85, 0.26, (_GAN,)),
    "316L": Melt(_liquid(26.9, 6881.0, 790.0), 1449.85, 2848.85, 0.33, (_GAN,)),
}


def _melt(melt) -> Melt:
    if isinstance(melt, Melt):
        return melt
    if melt not in MELTS:
        raise ValueError(f"melt: one of {', '.join(MELTS)} or a Melt, got {melt!r}")
    return MELTS[melt]


# -- the keyhole ---------------------------------------------------------------------------


def cavity_absorptivity(flat, aspect):
    """The absorptivity of a conical cavity whose walls absorb the fraction ``flat`` of the
    light that meets them, its depth ``aspect`` times the radius of its opening (Gouffé 1945):

    ``A = α (1 + (1 − α)(G − G₀)) / (α (1 − G) + G)``, ``G = 1/(1 + √(1 + s²))`` the share of
    the opening in the whole surface of the cavity (opening included), ``G₀ = 1/(1 + s²)``
    that of the light which the bottom sends straight out. ``A = α`` at ``s = 0``."""
    a, s = np.asarray(flat, dtype=float), np.asarray(aspect, dtype=float)
    if np.any((a <= 0) | (a > 1)) or np.any(s < 0):
        raise ValueError("cavity: absorptivity in (0, 1] and aspect >= 0")
    g, g0 = 1.0 / (1.0 + np.sqrt(1.0 + s * s)), 1.0 / (1.0 + s * s)
    out = a * (1.0 + (1.0 - a) * (g - g0)) / (a * (1.0 - g) + g)
    return float(out) if out.ndim == 0 else out


def keyhole_number(beam: Beam, melt, ambient: float = 20.0, *, absorptivity=None) -> float:
    """The keyhole number of Gan et al. (2021), ``Ke = η P / ((T_l − T₀) π ρ c √(a v r³))``,
    of the absorptivity ``η`` (that of the beam unless given)."""
    melt = _melt(melt)
    p, eta = melt.props, beam.absorptivity if absorptivity is None else float(absorptivity)
    rise = melt.melting - ambient
    if not rise > 0:
        raise ValueError("keyhole number: the melting temperature above the ambient one")
    root = math.sqrt(p.diffusivity * beam.speed * beam.radius**3)
    return eta * beam.power / (rise * math.pi * p.rho_c * root)


def keyhole_aspect(number, slope: float = GAN[0], threshold: float = GAN[1]):
    """The depth of the keyhole over the radius of the beam by the linear law of Gan et al.
    (2021), ``slope (Ke − threshold)``, none below the threshold. Their constants come from
    X-ray images of Ti-6Al-4V, 316 steel and 6061 aluminium."""
    out = np.maximum(slope * (np.asarray(number, dtype=float) - threshold), 0.0)
    return float(out) if out.ndim == 0 else out


def keyhole_depth(
    beam: Beam,
    thickness: float,
    melt,
    *,
    ambient: float = 20.0,
    front: float = FRONT,
    nodes: int = NODES,
) -> float:
    """The depth (mm) of the keyhole of a track: that at which its front wall, ``front`` radii
    ahead of the axis, is at the boiling temperature at half its depth. The keyhole grows from
    the flat surface: none (0) where this surface does not boil there; the whole thickness
    where the wall still boils at that depth. ``beam.absorptivity`` is that of a flat
    surface."""
    melt, h, r = _melt(melt), float(thickness), beam.radius
    if melt.boiling is None:
        return 0.0

    def excess(e: float) -> float:
        lit = beam.with_(absorptivity=cavity_absorptivity(beam.absorptivity, e / r))
        t = moving_source(front * r, 0.0, 0.5 * e, lit, h, melt.props, ambient=ambient,
                          nodes=nodes, penetration=e)  # fmt: skip
        return float(t) - melt.boiling

    if excess(0.0) <= 0:
        return 0.0
    low, high = 0.0, min(0.1 * r, h)
    while excess(high) > 0:
        if high >= h:
            return h
        low, high = high, min(1.3 * high, h)
    return float(brentq(excess, low, high, xtol=1e-6 * r))


# -- the pool ------------------------------------------------------------------------------


@dataclass(frozen=True)
class MeltPool:
    """The melt pool of a track: its ``width`` at the surface, its ``depth`` and its
    ``length`` along the track (mm), the depth of its keyhole (``penetration``, 0 in
    conduction), the absorptivity of its beam with the reflections in the keyhole, and what it
    was computed from. ``half_widths`` holds its half width at the ``depths`` of a grid, the
    cross-section that it leaves in the plate."""

    beam: Beam
    melt: Melt
    thickness: float
    ambient: float
    width: float
    depth: float
    length: float
    penetration: float
    absorptivity: float
    depths: np.ndarray = field(repr=False)
    half_widths: np.ndarray = field(repr=False)

    @property
    def regime(self) -> str:
        """``"none"`` (nothing melts), ``"conduction"`` or ``"keyhole"``."""
        if self.depth <= 0:
            return "none"
        return "keyhole" if self.penetration > 0 else "conduction"

    @property
    def aspect(self) -> float:
        """The depth of the keyhole over the radius of the beam."""
        return self.penetration / self.beam.radius

    @property
    def number(self) -> float:
        """The keyhole number, with the absorptivity of the keyhole."""
        return keyhole_number(self.beam, self.melt, self.ambient, absorptivity=self.absorptivity)

    @property
    def area(self) -> float:
        """The area (mm²) of the cross-section melted."""
        return 2.0 * float(np.trapezoid(self.half_widths, self.depths))

    def half_width(self, z):
        """The half width (mm) melted at the depths ``z`` (mm): 0 below the pool."""
        return np.interp(np.asarray(z, dtype=float), self.depths, self.half_widths, right=0.0)


def melt_pool(
    beam: Beam,
    thickness: float,
    melt,
    *,
    ambient: float = 20.0,
    front: float = FRONT,
    penetration: float | None = None,
    section: int = 24,
    nodes: int = NODES,
) -> MeltPool:
    """The melt pool of a beam moving on a plate of thickness ``thickness`` (mm).

    ``melt`` is a :class:`Melt` or a name of :data:`MELTS`; ``beam.absorptivity`` that of a
    flat surface (:meth:`Melt.beam` takes it from the alloy); ``front`` the place of the front
    wall of the keyhole (:func:`keyhole_depth`), or ``penetration`` the depth of the keyhole
    when it is known (0: conduction); ``section`` the number of depths at which the
    cross-section is kept.
    """
    melt, h, r = _melt(melt), float(thickness), beam.radius
    if penetration is None:
        e = keyhole_depth(beam, h, melt, ambient=ambient, front=front, nodes=nodes)
    else:
        e = float(penetration)
    eta = cavity_absorptivity(beam.absorptivity, e / r)
    lit = beam.with_(absorptivity=eta)
    kw = {"ambient": ambient, "nodes": nodes, "penetration": e}
    # Rosenthal's length of the pool behind a point source bounds the abscissae of the peaks
    rise = melt.melting - ambient
    if not rise > 0:
        raise ValueError("melt pool: the melting temperature above the ambient one")
    half = beam.length or r
    tail = lit.absorbed / (2.0 * math.pi * melt.props.k * rise) + 4.0 * half
    grid = np.concatenate([np.linspace(2.0 * half, -2.0 * half, 33),
                           -np.geomspace(2.0 * half, 2.0 * tail, 40)[1:]])  # fmt: skip

    def peak(y: float, z: float) -> float:
        """The highest temperature that the point ``(y, z)`` sees, over the melting one."""
        x, t = grid, moving_source(grid, y, z, lit, h, melt.props, **kw)
        for _ in range(2):  # finer about the highest
            i = int(np.argmax(t))
            x = np.linspace(x[max(i - 1, 0)], x[min(i + 1, len(x) - 1)], 13)
            t = moving_source(x, y, z, lit, h, melt.props, **kw)
        return float(t.max()) - melt.melting

    if peak(0.0, 0.0) <= 0:
        zero = np.zeros(2)
        return MeltPool(beam, melt, h, ambient, 0.0, 0.0, 0.0, e, eta, np.array([0.0, h]), zero)

    def reach(excess, start: float, most: float) -> float:
        """The distance, up to ``most``, at which ``excess`` falls through zero."""
        low, high = 0.0, min(start, most)
        while excess(high) > 0:
            if high >= most:
                return most
            low, high = high, min(1.5 * high, most)
        return float(brentq(excess, low, high, xtol=1e-6 * r))

    depth = reach(lambda z: peak(0.0, z), max(e, 0.5 * r), h)
    side = reach(lambda y: peak(y, 0.0), r, math.inf)

    # the length: the melting isotherm on the axis, ahead of and behind its hottest point
    def axis(x: float) -> float:
        return float(moving_source(x, 0.0, 0.0, lit, h, melt.props, **kw)) - melt.melting

    line = moving_source(grid, 0.0, 0.0, lit, h, melt.props, **kw)
    hot = float(grid[int(np.argmax(line))])
    length = reach(lambda d: axis(hot + d), half, math.inf)
    length += reach(lambda d: axis(hot - d), half, math.inf)

    # the cross-section: the peaks on a grid of depths, their isotherm between its columns
    z = depth * np.sin(0.5 * math.pi * np.linspace(0.0, 1.0, max(int(section), 3)))
    y = np.linspace(0.0, 1.3 * side, 41)
    x = np.concatenate([np.linspace(half, -2.0 * half, 40),
                        -np.geomspace(2.0 * half, 2.0 * tail, 80)[1:]])  # fmt: skip
    peaks = moving_source_grid(x, y, z, lit, h, melt.props, **kw).max(axis=0) - melt.melting
    widths = np.zeros(len(z))
    for k in range(len(z)):
        below = np.nonzero(peaks[:, k] <= 0)[0]
        j = int(below[0]) if len(below) else len(y) - 1
        if j > 0:
            p0, p1 = peaks[j - 1, k], peaks[j, k]
            widths[k] = y[j - 1] + (y[j] - y[j - 1]) * p0 / (p0 - p1)
    widths[0] = side
    if depth < h:
        widths[-1] = 0.0
    return MeltPool(beam, melt, h, ambient, 2.0 * side, depth, length, e, eta, z, widths)


@dataclass(frozen=True)
class MeltPoolFit:
    """The absorptivity of the flat surface and the place of the front wall fitted on measured
    tracks (:func:`fit_melt_pools`), the pools they give and their relative errors, ``(n, 2)``:
    the widths, then the depths."""

    absorptivity: float
    front: float
    pools: tuple[MeltPool, ...] = field(repr=False)
    errors: np.ndarray = field(repr=False)

    @property
    def rms(self) -> tuple[float, float]:
        """The root mean squares of the relative errors of the widths and of the depths."""
        w, d = np.sqrt(np.nanmean(self.errors**2, axis=0))
        return float(w), float(d)


def fit_melt_pools(
    tracks,
    thickness: float,
    melt,
    *,
    ambient: float = 20.0,
    absorptivity: float | None = None,
    front: float | None = None,
    nodes: int = NODES,
) -> MeltPoolFit:
    """Fit the absorptivity of the flat surface and the place of the front wall of the keyhole
    on measured ``tracks``, an iterable of ``(beam, width, depth)`` (mm; NaN where one was not
    measured), in the least squares of the relative errors. Either is held when given. The
    absorptivity of the beams is not read."""
    melt = _melt(melt)
    tracks = [(b, float(w), float(d)) for b, w, d in tracks]
    if not tracks:
        raise ValueError("fit: at least one track")
    measured = np.array([(w, d) for _, w, d in tracks])
    free = [name for name, v in (("absorptivity", absorptivity), ("front", front)) if v is None]
    if np.isfinite(measured).sum() < len(free):
        raise ValueError("fit: fewer measures than numbers to fit")

    def values(p) -> tuple[float, float]:
        found = dict(zip(free, p, strict=True))
        return (found.get("absorptivity", absorptivity), found.get("front", front))

    def pools(p) -> list[MeltPool]:
        a, f = values(p)
        kw = {"ambient": ambient, "front": float(f), "nodes": nodes, "section": 3}
        return [melt_pool(b.with_(absorptivity=float(a)), thickness, melt, **kw)
                for b, _, _ in tracks]  # fmt: skip

    def errors(p) -> np.ndarray:
        found = np.array([(q.width, q.depth) for q in pools(p)])
        return found / measured - 1.0

    p = np.array([])
    if free:
        start = {"absorptivity": 0.35, "front": FRONT}
        bounds = {"absorptivity": (0.02, 1.0), "front": (-1.0, 2.0)}

        def residuals(p):
            r = errors(p).ravel()
            return r[np.isfinite(r)]

        p = least_squares(
            residuals,
            [start[n] for n in free],
            bounds=tuple(zip(*(bounds[n] for n in free), strict=True)),
            diff_step=1e-2,
            xtol=1e-6,
        ).x
    a, f = values(p)
    return MeltPoolFit(float(a), float(f), tuple(pools(p)), errors(p))


# -- lack of fusion ------------------------------------------------------------------------


def fusion_index(width: float, depth: float, hatch: float, layer: float) -> float:
    """``(H/W)² + (L/D)²`` for tracks ``H`` apart in layers of thickness ``L``, their pools
    half ellipses of width ``W`` and depth ``D`` (Tang et al. 2017, their Eq. 2; ``D`` from the
    top of the bead, the cap above the previous layer included): the metal melts through
    up to 1, for tracks that lie over one another or turn from layer to layer; above 1 it is
    left unmelted between the tracks."""
    if not (hatch > 0 and layer > 0):
        raise ValueError("fusion: hatch and layer must be positive")
    if not (width > 0 and depth > 0):
        return math.inf
    return (hatch / width) ** 2 + (layer / depth) ** 2


def _stack(pool, hatch: float, layer: float) -> tuple[float, float, int]:
    """The hatch, the layer and how many layers above a point still melt it."""
    hatch, layer = float(hatch), float(layer)
    if not (hatch > 0 and layer > 0):
        raise ValueError("fusion: hatch and layer must be positive")
    return hatch, layer, max(1, math.ceil(pool.depth / layer))


def unmelted_fraction(
    pool,
    hatch: float,
    layer: float,
    *,
    rotation: float = 0.0,
    shift: float = 0.0,
    samples: int = 400,
) -> float:
    """The volume fraction that overlapping tracks leave unmelted: tracks ``hatch`` apart in
    layers of thickness ``layer`` (mm), turned by ``rotation`` degrees and shifted by
    ``shift`` hatches from a layer to the next. ``pool`` is a :class:`MeltPool`, or anything
    with a ``depth`` and a ``half_width(z)``.

    A point ``ζ`` below the top of its layer is ``ζ + jL`` below that of the ``j``-th layer
    above, whose tracks melt it within the half width of the pool at this depth. Layers whose
    tracks are parallel leave the points that none of them reaches; layers of different
    directions cross at random, and what they leave multiplies. This is exact for tracks that
    lie over one another, that cross at 90° or that never come back to their direction (67°);
    it is an approximation for the other divisors of 180° (60°, 45°)."""
    hatch, layer, count = _stack(pool, hatch, layer)
    n = int(samples)
    zeta = (np.arange(n) + 0.5) * layer / n
    y = (np.arange(n) + 0.5) * hatch / n
    groups: dict[float, list[int]] = {}
    for j in range(count):
        angle = round(math.fmod(j * float(rotation), 180.0) % 180.0, 6) % 180.0
        groups.setdefault(angle, []).append(j)
    left = np.ones(n)
    for layers in groups.values():
        if len(layers) == 1 or shift == 0:
            w = np.max([pool.half_width(zeta + j * layer) for j in layers], axis=0)
            left *= np.clip(1.0 - 2.0 * w / hatch, 0.0, None)
            continue
        dry = np.ones((n, n), dtype=bool)
        for j in layers:
            off = np.abs((y - j * shift * hatch + 0.5 * hatch) % hatch - 0.5 * hatch)
            dry &= off[None, :] >= pool.half_width(zeta + j * layer)[:, None]
        left *= dry.mean(axis=1)
    return float(left.mean())


def track_stack(
    pool,
    hatch: float,
    layer: float,
    *,
    rotation: float = 0.0,
    shift: float = 0.0,
    size=None,
    voxel_size: float | None = None,
):
    """The voxel image (``phase``: 1 the metal, 0 the powder that no track melted) of a block of
    overlapping tracks, along x in its first layer (see :func:`unmelted_fraction`): ``size``
    mm along each edge (default: six hatches across, six layers up), cubic voxels of
    ``voxel_size`` (default: an eighth of the smaller of the hatch and the layer). A
    :class:`~morphogen.image.VoxelImage`, to measure, to homogenize or to mesh."""
    from morphogen.image import VoxelImage

    hatch, layer, count = _stack(pool, hatch, layer)
    size = (6 * hatch, 6 * hatch, 6 * layer) if size is None else tuple(map(float, size))
    voxel = float(voxel_size) if voxel_size else min(hatch, layer) / 8.0
    dims = tuple(max(1, round(s / voxel)) for s in size)
    x, y, z = ((np.arange(n) + 0.5) * voxel for n in dims)
    metal = np.zeros(dims, dtype=np.uint8)
    own = np.floor(z / layer).astype(int)  # the layer of each plane of voxels
    for i in range(own[-1] + count):
        c, s = math.cos(math.radians(i * rotation)), math.sin(math.radians(i * rotation))
        across = -s * x[:, None] + c * y[None, :] - i * shift * hatch
        off = np.abs((across + 0.5 * hatch) % hatch - 0.5 * hatch)
        for k in np.nonzero((own <= i) & ((i + 1) * layer - z < pool.depth))[0]:
            metal[:, :, k] |= off < pool.half_width((i + 1) * layer - z[k])
    return VoxelImage(
        metal,
        spacing=(voxel,) * 3,
        metadata={"model": "track_stack", "hatch": hatch, "layer": layer,
                  "rotation": float(rotation), "shift": float(shift)},
    )  # fmt: skip
