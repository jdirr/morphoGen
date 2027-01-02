"""Struts as built by powder bed fusion: the surfaces that the process leaves on the struts
of a lattice, by the angle of each strut from the build plate, and the diameter with which a
strut as built bears its load.

**The surface.** A strut of radius ``r`` and axis ``t`` lies at ``α`` from the build plate
(``sin α = |t · b|``, ``b`` the build direction). As built, it is the union of:

* its melted core: the cylinder of radius ``r₀ = r + offset`` (the contours of the process
  may thicken or thin it), sliced in layers of thickness ``layer``: each layer holds the
  section of the cylinder at its mid-height across its thickness (the stair steps);
* the dross under it: the melt pool sinks into the loose powder under a downward surface,
  the more the flatter that surface. Around the strut, the outward normal ``n(θ)`` of the
  cylinder faces down by ``u(θ) = -n(θ) · b``, from ``-cos α`` to ``cos α``, and the dross
  is ``t = dross · max(u, 0)^p`` deep there (``p``: ``dross_exponent``): nothing on a
  vertical strut, the most under a horizontal one. Its part ``1 - beads`` is dense, a
  thickening of the core; the rest is beads of powder fused into lumps, spheres sunk by
  ``embedding`` times their diameter into the dense dross, their median diameter
  ``beads · t / (1 - embedding)`` (their tops at the depth ``t``) and their diameters
  spread as those of the powder (within its ``d10`` and ``d90`` over its ``d50``), as
  many as cover that surface once over with their discs (none whose median is below the
  ``d10``). The beads hold to the core, hardly to one another: they add volume and
  roughness under the downward surfaces, little stiffness;
* the reach of the melt pool below its layer: a pool melting the depth ``sink`` under each
  layer shifts the downward surfaces down by it, a thickening ``sink · max(u, 0)`` of the
  core along their normals (0 by default: the dross alone). With ``in_plane``, the offset
  is that of the contours in the plane of the layers: ``offset · √(1 - u²)`` along the
  normal, all of it on an upright surface, none on a horizontal one;
* a residual roughness of the melted surface: the self-affine field of
  :class:`~morphogen.lattices.roughness.Roughness` added to its radius, drawn apart (the
  particles and the beads of a seed the same with it or without it);
* the powder particles stuck to it: spheres of the log-normal law of the powder (its
  ``d10``, ``d50`` and ``d90``), sunk into the surface by ``embedding`` times their
  diameter (the neck that holds them), as many as cover the fraction ``coverage(u)`` of
  the surface with their discs: ``(up, side, down)`` on upward horizontal, vertical and
  downward horizontal surfaces, linear in ``u`` between them. Their number in each sector
  of the surface is a Poisson variable, their places uniform in it.

The particles and the beads are drawn across the core by thinning (:func:`_coupled_points`):
a thicker core keeps those of a thinner one at their places, moved outward with its
surface, and adds others, as many as their means grow. Each takes the quantile ``1 - w / λ``
of the law of its size, ``w`` the mean at which it is added and ``λ`` that of the core: the
smallest of the law when added, it grows with the core, and at each core the sizes are
independent and of their law. A strut, and the density of a cell, then change with the
offset continuously but where a particle or a bead is added, the smallest of its law;
drawn anew at each offset, they would jump by the size of the beads.

**The diameters.** :func:`strut_image` draws one strut, periodic along its axis (its
length a whole number of layers along the build direction). Its voxels give, as a scan
would (:func:`strut_measures`): the *volume* diameter ``2 √(V / π L)``; the *caliper*
diameter, the mean width of its sections across all directions, as calipers read it; the
*envelope*, the mean of the largest width of each section; the *inscribed* diameter, that
of the largest cylinder parallel to the axis inside the strut along its whole length (the
estimate of the stiffness of Suard et al. 2015); the offset of the centroid of the sections
from the axis, downward; and the aspect ratio of their equivalent ellipses. The circles
fitted to its sections (:func:`section_circles`), each to the piece of the section at the
axis, give the thickness along it and the deviation of its centres from the axis, as scans
of struts are measured. The *mechanical* diameter (:func:`axial_diameter`) is that of the
smooth cylinder of the same axial stiffness (Suard et al. 2015): ``2 √(A / π)``,
``E A = Σ₃₃ A_box`` the mean stress of the strut's box under a unit axial strain, the sides
of the strut free (the FFT solver, the void around it). The *bending* diameters
(:func:`bending_diameters`) are those of the smooth cylinders of the same bending
stiffness in the vertical plane (that of the axis and the build direction) and in the
horizontal one: the dross deepens the section in the vertical plane.

**The structure as built.** :func:`as_built` changes the diameter of each strut of a
structure by the difference between its mechanical and nominal diameters at its angle,
computed on a few angles and diameters (:func:`effective_diameters`) and interpolated: the
frames of beams, of circular sections, then stretch as the printed struts do. The
difference, not the ratio, is carried from one diameter to another, a skin of the same
thickness on every strut. In bending the struts as built differ from one plane to the
other, and their dross and particles fill the joints: a cell whose struts bend is
computed as built, :func:`as_built_image` drawing it for the FFT solver
(:func:`as_built_stiffness`). :func:`offset_for_density` finds the offset of the cores
that gives a periodic cell its measured relative density.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from morphogen.lattices.analysis import local_axes, periodic_cell
from morphogen.lattices.roughness import FIELDS, Roughness, _Canvas, _grid, _joint_radii

#: The quantile of the normal law at 0.9 (the d10 and d90 of a log-normal law).
_Z90 = 1.2815515655446004
#: The diameters of a strut (:func:`strut_measures`, :func:`axial_diameter`).
DIAMETERS = ("volume", "caliper", "envelope", "inscribed", "mechanical")
#: Its bending diameters, in the vertical and horizontal planes (:func:`bending_diameters`).
BENDING = ("bending_vertical", "bending_horizontal")
#: The measures of a strut beside its diameters.
MEASURES = ("offset", "aspect")
#: The build directions by their names.
_AXES = {"x": 0, "y": 1, "z": 2}
#: The cover of the beads of the dross: the sum of the areas of their discs over that of
#: the surface they sit on.
BEAD_COVER = 1.0
#: The sectors around a strut in which its particles and beads are counted, the mean
#: number in each that of its middle.
_SECTORS = 720
#: The streams of the particles and of the beads of a strut (:func:`_coupled_points`).
_PARTICLES, _BEADS = 1, 2


def build_vector(build) -> np.ndarray:
    """The unit build direction: a name (``"+z"``, ``"-x"``...) or a vector."""
    if isinstance(build, str):
        key = build.strip().lower()
        sign = -1.0 if key.startswith("-") else 1.0
        axis = _AXES.get(key.lstrip("+-"))
        if axis is None:
            raise ValueError(f"build: +x, -x, +y, -y, +z or -z, or a vector, got {build!r}")
        out = np.zeros(3)
        out[axis] = sign
        return out
    v = np.asarray(build, dtype=float).ravel()
    n = np.linalg.norm(v) if v.size == 3 else 0.0
    if not n > 0:
        raise ValueError("build: a direction name or a non-zero vector of three components")
    return v / n


def strut_angles(vectors, build="+z") -> np.ndarray:
    """The angles of struts of ``vectors`` (or of a structure) from the build plate, in
    degrees (0 lying on it, 90 upright)."""
    if hasattr(vectors, "vectors"):
        vectors = vectors.vectors()
    d = np.asarray(vectors, dtype=float).reshape(-1, 3)
    t = d / np.linalg.norm(d, axis=1)[:, None]
    return np.degrees(np.arcsin(np.clip(np.abs(t @ build_vector(build)), 0.0, 1.0)))


@dataclass(frozen=True)
class AsBuilt:
    """The surfaces that powder bed fusion leaves on struts (see the module), lengths in the
    unit of the structures: ``layer``, the thickness of the layers (0: no stair steps);
    ``powder``, the ``d10``, ``d50`` and ``d90`` of the powder; ``coverage``, the fractions
    of the surface that the stuck particles cover on upward horizontal, vertical and
    downward horizontal surfaces; ``embedding``, the depth to which they sink, a fraction
    of their diameter; ``dross``, its depth under a horizontal strut, and
    ``dross_exponent``, its fall with the slope of the surface; ``beads``, the part of the
    dross in beads (0: dense, a thickening of the core; 1: all beads); ``offset``, the
    change of the radius of the melted core; ``roughness``, the residual roughness of the
    melted surface (a :class:`~morphogen.lattices.roughness.Roughness`, its ``keep``
    unused) or None; ``build``, the build direction (``"+z"``...); ``sink``, the depth to
    which the melt reaches below each layer, on every downward surface; ``in_plane``,
    whether the offset is that of the contours in the plane of the layers (none on a
    horizontal surface) or the same on every surface.

    The defaults, in millimetres, are those of Ti-6Al-4V in layers of 30 µm from a powder
    of 15 to 55 µm: the dross, three quarters beads, fits the excess thickness measured by
    angle on such struts (Bagheri et al. 2017), the particles the roughness of upright
    ones, and the offset of −0.02 about the densities of octet lattices of the same group
    (see the guide to the lattices, section 10). The offset and the dross belong to each
    process: :func:`offset_for_density` gives a lattice its measured density."""

    layer: float = 0.03
    powder: tuple = (0.015, 0.03, 0.055)
    coverage: tuple = (0.15, 0.3, 0.6)
    embedding: float = 0.1
    dross: float = 0.3
    dross_exponent: float = 5.0
    beads: float = 0.75
    offset: float = -0.02
    roughness: Roughness | None = None
    build: object = "+z"
    sink: float = 0.0
    in_plane: bool = False

    def __post_init__(self):
        if not self.layer >= 0:
            raise ValueError("as built: layer >= 0")
        powder = tuple(float(v) for v in self.powder)
        if len(powder) != 3 or not 0 < powder[0] <= powder[1] <= powder[2]:
            raise ValueError("as built: powder (d10, d50, d90), positive and increasing")
        object.__setattr__(self, "powder", powder)
        coverage = tuple(float(v) for v in self.coverage)
        if len(coverage) != 3 or not all(0 <= c < 0.9 for c in coverage):
            raise ValueError("as built: coverage (up, side, down), each in [0, 0.9)")
        object.__setattr__(self, "coverage", coverage)
        if not 0 < self.embedding < 0.5:
            raise ValueError("as built: embedding in (0, 0.5), a fraction of the diameter")
        if not self.dross >= 0 or not self.dross_exponent > 0:
            raise ValueError("as built: dross >= 0 and dross_exponent > 0")
        if not self.sink >= 0:
            raise ValueError("as built: sink >= 0")
        if not 0 <= self.beads <= 1:
            raise ValueError("as built: beads in [0, 1], the part of the dross in beads")
        if self.roughness is not None and not isinstance(self.roughness, Roughness):
            raise ValueError("as built: roughness, a Roughness or None")
        build_vector(self.build)

    @classmethod
    def from_dict(cls, data: dict) -> AsBuilt:
        """An :class:`AsBuilt` from a mapping of its fields (``roughness``: a mapping of
        ``sq``, ``hurst`` and ``modes``)."""
        data = dict(data)
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"as built: unknown keys {unknown}")
        rough = data.get("roughness")
        if isinstance(rough, dict):
            rough = dict(rough)
            if "modes" in rough:
                rough["modes"] = tuple(rough["modes"])
            data["roughness"] = Roughness(**rough)
        for key in ("powder", "coverage"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out["powder"], out["coverage"] = list(self.powder), list(self.coverage)
        r = self.roughness
        out["roughness"] = None if r is None else {"sq": r.sq, "hurst": r.hurst,
                                                    "modes": list(r.modes)}  # fmt: skip
        if not isinstance(self.build, str):
            out["build"] = build_vector(self.build).tolist()
        return out

    def replace(self, **changes) -> AsBuilt:
        return replace(self, **changes)

    @property
    def direction(self) -> np.ndarray:
        return build_vector(self.build)

    def powder_law(self) -> tuple[float, float]:
        """The median and the standard deviation of the logarithm of the diameters of the
        powder (log-normal through ``d10`` and ``d90``)."""
        d10, d50, d90 = self.powder
        return d50, math.log(d90 / d10) / (2.0 * _Z90)

    def particle_area(self) -> float:
        """The mean area of the disc of a particle, ``π E[d²] / 4``."""
        median, sigma = self.powder_law()
        return 0.25 * math.pi * median**2 * math.exp(2.0 * sigma**2)

    def coverage_at(self, u) -> np.ndarray:
        """The fraction of the surface covered by stuck particles where it faces down by
        ``u`` (-1 up, 0 vertical, 1 down)."""
        return np.interp(np.asarray(u, dtype=float), (-1.0, 0.0, 1.0), self.coverage)

    def dross_at(self, u) -> np.ndarray:
        """The depth of the dross where the surface faces down by ``u``."""
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return self.dross * u**self.dross_exponent

    def fused_at(self, u) -> np.ndarray:
        """The dense thickening of the core, beyond its ``offset``, where its surface faces
        down by ``u``: the reach of the melt below its layer, the dense part of the dross
        and, for an offset in the plane of the layers, what it lacks along the normal."""
        u = np.clip(np.asarray(u, dtype=float), -1.0, 1.0)
        out = self.sink * np.maximum(u, 0.0) + (1.0 - float(self.beads)) * self.dross_at(u)
        if self.in_plane:
            out = out + self.offset * (np.sqrt(1.0 - u**2) - 1.0)
        return out

    def deepest_at(self, u) -> np.ndarray:
        """The farthest the dross reaches where the surface faces down by ``u``: its
        depth under that of the melt, its largest beads beyond it."""
        _, d50, d90 = self.powder
        return self.fused_at(u) + self.dross_at(u) * float(self.beads) * d90 / d50

    def particle_diameters(self, n: int, rng) -> np.ndarray:
        """``n`` diameters of the log-normal law of the powder, within half its d10 and
        one and a half times its d90."""
        return _powder_diameters(self, rng.standard_normal(int(n)))

    def largest_particle(self) -> float:
        return 1.5 * self.powder[2] if max(self.coverage) > 0 else 0.0

    def voxel_size(self, radius: float) -> float:
        """The default voxel of a strut of ``radius``: the least of a quarter of ``d10``
        (with particles), a third of the layer and a twelfth of the radius."""
        h = radius / 12.0
        if max(self.coverage) > 0:
            h = min(h, 0.25 * self.powder[0])
        if self.layer > 0:
            h = min(h, self.layer / 3.0)
        return h


def _strut_length(length: float, alpha: float, layer: float) -> float:
    """A length near ``length`` across a whole number of layers along the build direction
    (the steps periodic along the strut): ``length`` itself when the layers are none, or
    so nearly parallel to the strut that it crosses none."""
    s = math.sin(alpha)
    if layer <= 0 or s * length < 0.5 * layer:
        return float(length)
    return round(s * length / layer) * layer / s


def _powder_diameters(surface: AsBuilt, deviates) -> np.ndarray:
    """The diameters of the powder of ``surface`` for standard normal ``deviates``: its
    log-normal law, within half its d10 and one and a half times its d90."""
    median, sigma = surface.powder_law()
    d = median * np.exp(sigma * np.asarray(deviates, dtype=float))
    return np.clip(d, 0.5 * surface.powder[0], 1.5 * surface.powder[2])


def _coupled_points(stream, kind: int, expected):
    """The points of a Poisson process around a strut, ``expected[j]`` of them on average
    in its sector ``j``, coupled across their means by thinning. Candidates are drawn in
    layers, as many in each as a Poisson variable of a unit mean per sector, each layer
    from a random stream of its own (``stream``, the entropy of the strut, with ``kind``
    and the index of the layer); each candidate has its place around the strut and along
    it and a mark ``w`` uniform within its layer (``[m, m + 1)`` in the m-th), and a
    sector of mean ``λ`` keeps the candidates whose mark is below it, each with the
    standard normal deviate of the quantile ``1 - w / λ`` (its size). The candidates kept
    in a sector are as many as a Poisson variable of that mean, their places uniform in
    it and their quantiles uniform and independent; a larger mean keeps them all, raises
    their quantiles and adds others at the lowest. Returns, for the points kept, their
    sectors, their places within them and along the strut (fractions in [0, 1)) and their
    deviates."""
    from scipy.special import ndtri

    expected = np.asarray(expected, dtype=float)
    sectors = len(expected)
    found = []
    for layer in range(math.ceil(float(np.max(expected, initial=0.0)))):
        seed = np.random.SeedSequence([int(v) for v in stream], spawn_key=(int(kind), layer))
        rng = np.random.default_rng(seed)
        n = int(rng.poisson(sectors))
        around = sectors * rng.uniform(size=n)
        mark = layer + rng.uniform(size=n)
        along = rng.uniform(size=n)
        sector = np.minimum(around.astype(np.int64), sectors - 1)
        mean = expected[sector]
        keep = mark < mean
        deviate = ndtri(1.0 - mark[keep] / mean[keep])
        found.append((sector[keep], (around - sector)[keep], along[keep], deviate))
    if not found:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0), np.zeros(0)
    return tuple(np.concatenate(parts) for parts in zip(*found, strict=True))


def _particles(surface: AsBuilt, length, r0, b1, b2, height, stream):
    """The particles stuck to a strut of core ``r0``: their abscissae ``s``, angles ``θ``
    around the axis (from its first local axis, whose part of the build direction is
    ``b1``, ``b2`` that of the second), the distances of their centres from the axis and
    their radii. ``height(s, θ)``: the roughness of the surface, or None. ``stream``: the
    entropy of the strut; its particles are drawn by thinning (:func:`_coupled_points`),
    a larger core keeping those of a smaller one, grown."""
    if max(surface.coverage) <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    width = 2.0 * np.pi / _SECTORS
    theta0 = -np.pi + (np.arange(_SECTORS) + 0.5) * width
    u = -(b1 * np.cos(theta0) + b2 * np.sin(theta0))
    radius = r0 + surface.fused_at(u)
    expected = surface.coverage_at(u) / surface.particle_area() * radius * width * length
    sector, place, along, deviate = _coupled_points(stream, _PARTICLES, expected)
    theta = -np.pi + (sector + place) * width
    s = along * length
    r = 0.5 * _powder_diameters(surface, deviate)
    u = -(b1 * np.cos(theta) + b2 * np.sin(theta))
    base = r0 + surface.fused_at(u)
    if height is not None and len(s):
        base = base + height(s, theta)
    return s, theta, base + r * (1.0 - 2.0 * surface.embedding), r


def _beads(surface: AsBuilt, length, r0, b1, b2, height, stream):
    """The beads of the dross of a strut of core ``r0`` (the arguments as for
    :func:`_particles`): their abscissae, angles, the distances of their centres from the
    axis and their radii. Where the dross is ``t`` deep, its part ``beads`` is beads of
    median diameter ``beads t / (1 - embedding)`` sunk by ``embedding`` times their
    diameter into the dense dross under them (the tops of the median ones at the depth of
    the dross), their diameters spread as those of the powder within its ``d10`` and
    ``d90`` over its ``d50``, as many as cover that surface :data:`BEAD_COVER` times over
    with their discs; none where the median is below the ``d10`` of the powder. Drawn by
    thinning (:func:`_coupled_points`), a larger core keeping those of a smaller one,
    grown."""
    beta = float(surface.beads)
    if beta <= 0 or surface.dross <= 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    sink = float(surface.embedding)
    spread = surface.powder_law()[1]
    width = 2.0 * np.pi / _SECTORS
    theta0 = -np.pi + (np.arange(_SECTORS) + 0.5) * width
    u = -(b1 * np.cos(theta0) + b2 * np.sin(theta0))
    depth = surface.dross_at(u)
    diameter = beta * depth / (1.0 - sink)
    big = diameter >= surface.powder[0]
    area = 0.25 * np.pi * np.where(big, diameter, 1.0) ** 2 * math.exp(2.0 * spread**2)
    base = r0 + surface.fused_at(u)
    expected = np.where(big, BEAD_COVER * base * width * length / area, 0.0)
    sector, place, along, deviate = _coupled_points(stream, _BEADS, expected)
    theta = -np.pi + (sector + place) * width
    s = along * length
    u = -(b1 * np.cos(theta) + b2 * np.sin(theta))
    depth = surface.dross_at(u)
    d10, d50, d90 = surface.powder
    factor = np.clip(np.exp(spread * deviate), d10 / d50, d90 / d50)
    r = 0.5 * beta * depth / (1.0 - sink) * factor
    base = r0 + surface.fused_at(u)
    if height is not None and len(s):
        base = base + height(s, theta)
    return s, theta, base + r * (1.0 - 2.0 * sink), r


def _height_function(surface: AsBuilt, length, r0, rng):
    """The roughness of a strut (``h(s, θ)``, its coefficients and their sum of moduli),
    or None."""
    rough = surface.roughness
    if rough is None or rough.sq <= 0:
        return None, None, 0.0
    coefficients = rough.coefficients(length, r0, rng)

    def height(s, theta):
        return rough.height(coefficients, np.asarray(s, float), np.asarray(theta, float), length)

    return height, coefficients, float(np.abs(coefficients).sum())


def strut_image(
    diameter: float,
    angle: float,
    surface: AsBuilt,
    *,
    length: float | None = None,
    voxel_size: float | None = None,
    seed: int = 0,
    field: str = "phase",
):
    """The voxel image of one strut of ``diameter``, at ``angle`` degrees from the build
    plate, as built with ``surface`` (see the module): its axis along z through the
    origin, periodic along it over about ``length`` (three diameters by default, made a
    whole number of layers along the build direction), the build direction ``(cos α, 0,
    sin α)`` (the strut faces down toward -x); voxels of ``voxel_size``
    (:meth:`AsBuilt.voxel_size` by default; along the axis, the nearest that divides the
    length); the box the solid with two voxels of void around it across the axis, the
    voxels cut off from the strut by the resolution removed. ``field``: the ``phase``
    (uint8, 1 the strut) or the ``level_set`` (negative inside). A
    :class:`~morphogen.image.VoxelImage`."""
    from morphogen.domain import Domain, Grid
    from morphogen.image import VoxelImage

    if field not in FIELDS:
        raise ValueError(f"field: one of {', '.join(FIELDS)}")
    r = 0.5 * float(diameter)
    if not r > 0:
        raise ValueError("strut: diameter > 0")
    if not 0.0 <= float(angle) <= 90.0:
        raise ValueError("strut: angle from the build plate, from 0 to 90 degrees")
    r0 = r + float(surface.offset)
    if not r0 > 0:
        raise ValueError("strut: the offset leaves no core")
    alpha = math.radians(float(angle))
    ca, sa = math.cos(alpha), math.sin(alpha)
    h = float(voxel_size) if voxel_size else surface.voxel_size(r)
    total = _strut_length(float(length) if length else 3.0 * float(diameter), alpha,
                          surface.layer)  # fmt: skip
    nz = max(4, round(total / h))
    hz = total / nz
    # the particles and beads from the stream [seed, 1], the roughness from a stream of its
    # own, [seed, 2]: the particles and beads the same without it
    stream = (int(seed), 1)
    field_rng = np.random.default_rng([int(seed), 2])
    height, coefficients, reach_h = _height_function(surface, total, r0, field_rng)
    # the farthest the surface goes from the axis: its roughness, the steps (half a layer
    # along the build direction, its part across the axis), the particles
    steps = 0.5 * float(surface.layer) * ca
    reach = r0 + reach_h + steps + 2.0 * surface.largest_particle() + 2.0 * h
    below = reach + float(surface.deepest_at(ca))
    # the voxels on a lattice fixed about the axis (their centres at half a voxel from it,
    # and whole voxels on), whatever the core: a change of the offset moves the surface
    # across the voxels, not the voxels
    left, right = math.ceil(below / h), math.ceil(reach / h)
    nx, ny = left + right, 2 * right
    origin = np.array([-left * h, -right * h, 0.0])
    spacing = np.array([h, h, hz])
    canvas = _Canvas(origin, spacing, (nx, ny, nz), True, 4.0 * h)
    x = origin[0] + (np.arange(nx) + 0.5) * h
    y = origin[1] + (np.arange(ny) + 0.5) * h
    gx, gy = np.meshgrid(x, y, indexing="ij")
    theta = np.arctan2(gy, gx)
    thick = r0 + surface.fused_at(-ca * np.cos(theta))
    if coefficients is not None:
        nn = (coefficients.shape[1] - 1) // 2
        around = np.exp(1j * np.outer(theta.ravel(), np.arange(-nn, nn + 1)))
        along = np.arange(coefficients.shape[0])
    for k in range(nz):
        z = (k + 0.5) * hz
        if surface.layer > 0:
            zb = z * sa + gx * ca
            shift = (np.floor(zb / surface.layer) + 0.5) * surface.layer - zb
            rho = np.hypot(gx + shift * ca, gy)
        else:
            rho = np.hypot(gx, gy)
        level = rho - thick
        if coefficients is not None:
            row = np.exp(2j * np.pi * along * z / total) @ coefficients
            level = level - np.real(around @ row).reshape(level.shape)
        band = canvas.band
        canvas.data[:, :, k] = np.minimum(canvas.data[:, :, k], np.clip(level, -band, band))
    # the particles, on the frame of the strut (its first axis x, its second y)
    s, th, dist, radii = _particles(surface, total, r0, ca, 0.0, height, stream)
    centres = np.stack([dist * np.cos(th), dist * np.sin(th), s], axis=1)
    canvas.spheres(centres, radii)
    s, th, dist, beads = _beads(surface, total, r0, ca, 0.0, height, stream)
    canvas.spheres(np.stack([dist * np.cos(th), dist * np.sin(th), s], axis=1), beads)
    solid = _attached(canvas.data < 0)
    keep = np.argwhere(solid.any(axis=2))
    if not len(keep):
        raise ValueError("strut: no solid at this resolution")
    lo = np.maximum(keep.min(axis=0) - 2, 0)
    hi = np.minimum(keep.max(axis=0) + 3, (nx, ny))
    data = np.where(solid, canvas.data, np.abs(canvas.data))[lo[0] : hi[0], lo[1] : hi[1]]
    solid = solid[lo[0] : hi[0], lo[1] : hi[1]]
    origin = origin + np.array([lo[0] * h, lo[1] * h, 0.0])
    dims = data.shape
    domain = Domain(size=tuple(spacing * dims), origin=tuple(origin), periodic=True)
    grid = Grid(domain, tuple(int(v) for v in dims))
    metadata = {
        "model": "strut_as_built",
        "diameter": float(diameter),
        "angle": float(angle),
        "length": float(total),
        "seed": int(seed),
        "particles": len(radii),
        "beads": len(beads),
        "surface": surface.to_dict(),
    }
    if field == "level_set":
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=metadata)
    return VoxelImage.from_grid(solid.astype(np.uint8), grid, metadata=metadata)


def _attached(solid: np.ndarray) -> np.ndarray:
    """The voxels of ``solid`` joined to its largest part (through faces, edges or corners,
    as the nodes of the voxels join them; periodic along the third axis)."""
    from scipy import ndimage

    labels, n = ndimage.label(solid, structure=np.ones((3, 3, 3), dtype=bool))
    if n <= 1:
        return solid
    # the parts joined across the periodic faces along the axis
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first, last = labels[:, :, 0], labels[:, :, -1]
    nx, ny = first.shape
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a = last[max(0, -di) : nx - max(0, di), max(0, -dj) : ny - max(0, dj)]
            b = first[max(0, di) : nx + min(0, di) or None, max(0, dj) : ny + min(0, dj) or None]
            both = (a > 0) & (b > 0)
            for p, q in np.unique(np.stack([a[both], b[both]], axis=1), axis=0):
                rp, rq = find(int(p)), find(int(q))
                if rp != rq:
                    parent[rp] = rq
    roots = np.array([find(i) for i in range(n + 1)])
    merged = roots[labels]
    sizes = np.bincount(merged.ravel(), minlength=n + 1)
    sizes[0] = 0
    return merged == int(np.argmax(sizes))


def strut_measures(image) -> dict:
    """The measures of a strut of :func:`strut_image` (lengths in its unit): its
    ``volume``, ``caliper``, ``envelope`` and ``inscribed`` diameters, the ``offset`` of
    the centroid of its sections from the axis toward the downward side, their ``aspect``
    ratio (that of their equivalent ellipse) and its length."""
    from scipy import ndimage

    solid = np.asarray(image.data).astype(bool)
    hx, hy, hz = (float(v) for v in image.spacing)
    nx, ny, nz = solid.shape
    length = hz * nz
    x = image.origin[0] + (np.arange(nx) + 0.5) * hx
    y = image.origin[1] + (np.arange(ny) + 0.5) * hy
    gx, gy = np.meshgrid(x, y, indexing="ij")
    phi = np.linspace(0.0, np.pi, 36, endpoint=False)
    cp, sp = np.cos(phi), np.sin(phi)
    # the widths between the extreme centres of the voxels, plus half a voxel: unbiased
    # on the sections of smooth cylinders within a fifth of a voxel
    pad = 0.25 * (hx + hy)
    caliper, envelope, aspect, cx, cy = [], [], [], [], []
    for k in range(nz):
        m = solid[:, :, k]
        if not m.any():
            caliper.append(0.0)
            envelope.append(0.0)
            continue
        px, py = gx[m], gy[m]
        proj = np.outer(px, cp) + np.outer(py, sp)
        widths = proj.max(axis=0) - proj.min(axis=0) + pad
        caliper.append(float(widths.mean()))
        envelope.append(float(widths.max()))
        mx, my = px.mean(), py.mean()
        cx.append(mx)
        cy.append(my)
        dx, dy = px - mx, py - my
        cov = np.array([[dx @ dx, dx @ dy], [dx @ dy, dy @ dy]]) / len(px)
        lam = np.linalg.eigvalsh(cov + np.diag([hx * hx, hy * hy]) / 12.0)
        aspect.append(float(np.sqrt(lam[1] / lam[0])))
    common = solid.all(axis=2)
    if common.any():
        # the distance from the centre of a voxel to the nearest centre outside, plus half
        # a voxel: the radius of smooth cylinders within a fifth of a voxel
        depth = ndimage.distance_transform_edt(np.pad(common, 1), sampling=(hx, hy))
        inscribed = 2.0 * (float(depth.max()) + 0.25 * (hx + hy))
    else:
        inscribed = 0.0
    volume = float(solid.sum()) * hx * hy * hz
    return {
        "volume": 2.0 * math.sqrt(volume / (math.pi * length)),
        "caliper": float(np.mean(caliper)),
        "envelope": float(np.mean(envelope)),
        "inscribed": inscribed,
        "offset": -float(np.mean(cx)) if cx else 0.0,
        "aspect": float(np.mean(aspect)) if aspect else 1.0,
        "length": length,
    }


def section_circles(image) -> dict:
    """The circles fitted to the sections of a strut of :func:`strut_image`, as scans of
    struts are measured (Melancon et al. 2017): in each section across the axis, the circle
    nearest, in the least squares of the distances, to the outline of the strut (the
    midpoints of the faces between its solid and void voxels). The strut is the piece of
    the solid of the section (its voxels joined through their sides or corners) that holds
    the axis, or the nearest to it: a bead or a particle that holds to the strut in other
    sections may lie apart from it in this one, and is left out, as on a scan (with it,
    the circle would be drawn toward it, or flatten toward the line through the pieces,
    its radius without bound). Not the largest piece: under a lying strut, the beads may
    cut a piece apart from it larger than its own section. Arrays along the strut (lengths
    in its unit): their diameters, the ``thickness``; their ``centre``, two coordinates
    each in the axes of the image across the strut (its downward side toward -x); and the
    ``deviation`` of their centres from the axis."""
    from scipy import ndimage

    solid = np.asarray(image.data).astype(bool)
    hx, hy, _ = (float(v) for v in image.spacing)
    ox, oy = float(image.origin[0]), float(image.origin[1])
    # the squared distances of the centres of the voxels of a section from the axis
    x = ox + (np.arange(solid.shape[0]) + 0.5) * hx
    y = oy + (np.arange(solid.shape[1]) + 0.5) * hy
    near = np.add.outer(x * x, y * y)
    joined = np.ones((3, 3), dtype=bool)
    thickness, centres = [], []
    for k in range(solid.shape[2]):
        m = solid[:, :, k]
        labels, n = ndimage.label(m, structure=joined)
        if n > 1:
            # the piece whose nearest voxel is nearest to the axis
            closest = ndimage.minimum(near, labels, np.arange(1, n + 1))
            m = labels == 1 + int(np.argmin(closest))
        i1, j1 = np.nonzero(m[:-1, :] != m[1:, :])
        i2, j2 = np.nonzero(m[:, :-1] != m[:, 1:])
        if len(i1) + len(i2) < 3:
            continue
        x = ox + np.concatenate([i1 + 1.0, i2 + 0.5]) * hx
        y = oy + np.concatenate([j1 + 0.5, j2 + 1.0]) * hy
        cx, cy, radius = _circle(x, y)
        thickness.append(2.0 * radius)
        centres.append((cx, cy))
    centre = np.array(centres, dtype=float).reshape(-1, 2)
    return {
        "thickness": np.array(thickness, dtype=float),
        "centre": centre,
        "deviation": np.hypot(centre[:, 0], centre[:, 1]),
    }


def _circle(x, y, steps: int = 50) -> tuple[float, float, float]:
    """The centre and radius of the circle nearest to the points ``(x, y)`` in the least
    squares of their distances to it: Gauss-Newton from the algebraic fit (Kasa)."""
    a = np.column_stack([x, y, np.ones_like(x)])
    d, e, f = np.linalg.lstsq(a, -(x * x + y * y), rcond=None)[0]
    cx, cy = -0.5 * float(d), -0.5 * float(e)
    radius = math.sqrt(max(cx * cx + cy * cy - float(f), 0.0))
    for _ in range(steps):
        dx, dy = x - cx, y - cy
        rho = np.maximum(np.hypot(dx, dy), 1e-300)
        jac = np.column_stack([-dx / rho, -dy / rho, -np.ones_like(rho)])
        step = np.linalg.lstsq(jac, radius - rho, rcond=None)[0]
        cx, cy, radius = cx + float(step[0]), cy + float(step[1]), radius + float(step[2])
        if np.abs(step).max() <= 1e-12 * max(radius, 1e-300):
            break
    return cx, cy, radius


def axial_diameter(image, material=None, *, tol: float = 1e-4) -> float:
    """The mechanical diameter of a strut of :func:`strut_image`: that of the smooth
    cylinder of the same axial stiffness, ``2 √(Σ₃₃ A_box / π E)`` under a unit axial
    strain of its box, periodic along the strut, its sides free (``material``: as in
    :func:`~morphogen.lattices.analysis.material_values`, by default Poisson's ratio
    0.3)."""
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.homogenization.core import Loading
    from morphogen.lattices.analysis import material_values

    young, poisson, _ = material_values(material)
    loads = {"axial": Loading("strain", (0.0, 0.0, 1.0, 0.0, 0.0, 0.0))}
    res = homogenize(image, {0: VOID, 1: Material(young=young, poisson=poisson)},
                     properties=(), loadings=loads, tol=tol)  # fmt: skip
    s33 = res["axial.periodic"].components()["S33"]
    area = max(s33, 0.0) * float(image.size[0]) * float(image.size[1]) / young
    return 2.0 * math.sqrt(area / math.pi)


def _bending_stiffness(image, axis: int, young: float, poisson: float, tol: float) -> float:
    """The bending stiffness ``EI`` of a strut of :func:`strut_image` about the axis
    across it that is not ``axis`` (0: the curvature in the plane of x and the strut, 1:
    in that of y): each column of voxels along ``axis`` expands along the strut by its
    coordinate, the eigenstrain ``κ x`` of a curvature ``κ = 1`` that the periodicity
    prevents; free of axial force, the moment of the stress is ``EI κ``."""
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.homogenization.core import Loading

    solid = np.asarray(image.data).astype(bool)
    n = solid.shape[axis]
    coord = float(image.origin[axis]) + (np.arange(n) + 0.5) * float(image.spacing[axis])
    present = np.flatnonzero(solid.any(axis=tuple(a for a in range(3) if a != axis)))
    if not len(present):
        return 0.0
    # a phase per column, at most 254 (the labels in a byte): neighbours share one beyond
    width = -(-(int(present[-1] - present[0]) + 1) // 254)
    index = (np.arange(n) - int(present[0])) // width
    shape = [1, 1, 1]
    shape[axis] = n
    labels = np.where(solid, np.broadcast_to(index.reshape(shape), solid.shape) + 1, 0)
    count = int(index[present[-1]]) + 1
    start = int(present[0])
    materials = {0: VOID}
    for b in range(count):
        centre = float(coord[start + b * width : start + (b + 1) * width].mean())
        materials[b + 1] = Material(young=young, poisson=poisson, expansion=(0.0, 0.0, centre))
    loads = {"bend": Loading("mixed", (0.0,) * 6, (True, True, False, True, True, True),
                             temperature=1.0)}  # fmt: skip
    res = homogenize(image.with_data(labels.astype(np.uint8)), materials, properties=(),
                     loadings=loads, tol=tol, fields=True)  # fmt: skip
    szz = np.nan_to_num(np.asarray(res["bend.periodic"].solution.fields["stress"])[..., 2])
    x = np.broadcast_to(coord.reshape(shape), solid.shape)
    moment = float(np.sum(np.where(solid, szz * x, 0.0))) * float(np.prod(image.spacing))
    return abs(moment) / float(image.size[2])


def bending_diameters(image, material=None, *, tol: float = 1e-4) -> tuple[float, float]:
    """The bending diameters of a strut of :func:`strut_image`: those of the smooth
    cylinders of its bending stiffness in the vertical plane (that of its axis and the
    build direction, where the dross and the steps lie) and in the horizontal plane across
    it, ``(64 EI / π E)^¼`` (``material``: as in :func:`axial_diameter`)."""
    from morphogen.lattices.analysis import material_values

    young, poisson, _ = material_values(material)
    return tuple(
        float((64.0 * _bending_stiffness(image, axis, young, poisson, tol) / (math.pi * young))
              ** 0.25)
        for axis in (0, 1)
    )  # fmt: skip


#: The struts of polyamide 12 sintered by laser in layers of 0.1 mm from a powder of 55 µm, then
#: sandblasted (mm): the ``dross`` and the ``offset`` bring the struts of 0.7 to 1.5 mm to the
#: diameters that Cobian et al. (2024, table 4) measured on their tomographies, to 0.05 mm (root
#: mean square; the scatter of the struts); the spread of the powder, the coverage and the
#: embedding are those of a sintered surface, which these diameters do not tell apart
SINTERED_PA12 = AsBuilt(
    layer=0.1,
    powder=(0.04, 0.055, 0.075),
    coverage=(0.3, 0.3, 0.3),
    embedding=0.3,
    dross=0.1,
    dross_exponent=2.0,
    beads=0.0,
    offset=-0.015,
)


def effective_diameters(
    diameter: float,
    angles,
    surface: AsBuilt,
    *,
    seeds=(0, 1),
    length: float | None = None,
    voxel_size: float | None = None,
    material=None,
    tol: float = 1e-4,
    bending: bool = True,
) -> list[dict]:
    """The diameters of struts of ``diameter`` as built with ``surface`` at each of
    ``angles`` (degrees from the build plate): for each angle, the means over ``seeds`` of
    the measures of :func:`strut_measures`, of the ``mechanical`` diameter
    (:func:`axial_diameter`) and, with ``bending``, of the bending diameters in the
    vertical and horizontal planes (``bending_vertical``, ``bending_horizontal``:
    :func:`bending_diameters`), their standard deviations (``<name>_sd``, with several
    seeds), the numbers of ``particles`` and ``beads``, the ``change`` of the diameter
    (mechanical minus nominal) and the ``factor`` (mechanical over nominal)."""
    rows = []
    keys = DIAMETERS + (BENDING if bending else ())
    for angle in np.atleast_1d(np.asarray(angles, dtype=float)):
        found = []
        for seed in seeds:
            image = strut_image(diameter, float(angle), surface, length=length,
                                voxel_size=voxel_size, seed=int(seed))  # fmt: skip
            m = strut_measures(image)
            m["mechanical"] = axial_diameter(image, material, tol=tol)
            if bending:
                m["bending_vertical"], m["bending_horizontal"] = bending_diameters(
                    image, material, tol=tol
                )
            m["particles"] = image.metadata["particles"]
            m["beads"] = image.metadata["beads"]
            found.append(m)
        row = {"angle": float(angle), "nominal": float(diameter)}
        for key in (*keys, *MEASURES, "particles", "beads", "length"):
            values = np.array([m[key] for m in found], dtype=float)
            row[key] = float(values.mean())
            if len(found) > 1 and key not in ("length",):
                row[f"{key}_sd"] = float(values.std(ddof=1))
        row["change"] = row["mechanical"] - row["nominal"]
        row["factor"] = row["mechanical"] / row["nominal"]
        row["seeds"] = len(found)
        rows.append(row)
    return rows


def _levels(values, tol: float, most: int, low: float, high: float) -> np.ndarray:
    """The distinct ``values`` within ``tol``, or ``most`` levels from ``low`` to ``high``
    when they are more."""
    v = np.sort(np.asarray(values, dtype=float))
    distinct = [v[0]]
    for x in v[1:]:
        if x - distinct[-1] > tol:
            distinct.append(x)
    if len(distinct) <= most:
        return np.array(distinct)
    return np.linspace(low, high, most)


def change_of_diameter(table, angles, diameters) -> np.ndarray:
    """The change of the diameter (mechanical minus nominal) of struts at ``angles`` and of
    ``diameters`` from the rows of :func:`effective_diameters` (``table``): linear in the
    angle at each nominal diameter of the table, then in the diameter between them (the
    nearest beyond them)."""
    rows = list(table)
    if not rows:
        raise ValueError("as built: an empty table")
    nominal = np.array(sorted({float(r["nominal"]) for r in rows}))
    angles = np.asarray(angles, dtype=float)
    diameters = np.asarray(diameters, dtype=float)
    columns = []
    for d in nominal:
        mine = sorted((r for r in rows if float(r["nominal"]) == d), key=lambda r: r["angle"])
        a = np.array([r["angle"] for r in mine])
        c = np.array([r["change"] for r in mine])
        columns.append(np.interp(angles, a, c))
    columns = np.array(columns)
    if len(nominal) == 1:
        return columns[0]
    out = np.empty_like(angles)
    for i in range(len(angles)):
        out[i] = np.interp(diameters[i], nominal, columns[:, i])
    return out


def as_built(
    structure,
    surface: AsBuilt,
    *,
    table=None,
    angles=None,
    diameters=None,
    seeds=(0,),
    length: float | None = None,
    voxel_size: float | None = None,
    material=None,
    tol: float = 1e-4,
):
    """The structure whose struts bear as built with ``surface``: the diameter of each
    strut changed by the difference between the mechanical and nominal diameters of its
    angle from the build plate and of its diameter (:func:`change_of_diameter`), the
    factors of the radii of the struts times the new radius over the old. The ``table``
    of :func:`effective_diameters`, or its computation on ``angles`` (the distinct angles of
    the struts within 1°, or 7 from 0 to 90 when they are more) and ``diameters`` (the
    distinct nominal diameters within 1 %, or 3 from the least to the largest) with
    ``seeds``, ``length``, ``voxel_size``, ``material`` and ``tol`` (without the bending
    diameters, which circular sections cannot take). The history of the structure notes
    the table."""
    radii = structure.radii
    present = radii > 0
    ang = strut_angles(structure.vectors(), surface.build)
    if table is None:
        if angles is None:
            angles = _levels(ang[present], 1.0, 7, 0.0, 90.0)
        if diameters is None:
            d = 2.0 * radii[present]
            levels = _levels(np.log(d), 0.01, 3, float(np.log(d.min())), float(np.log(d.max())))
            diameters = np.exp(levels)
        table = []
        for d in np.atleast_1d(diameters):
            table += effective_diameters(float(d), angles, surface, seeds=seeds, length=length,
                                         voxel_size=voxel_size, material=material, tol=tol,
                                         bending=False)  # fmt: skip
    change = change_of_diameter(table, ang, 2.0 * radii)
    new = radii + 0.5 * change
    if np.any(new[present] <= 0):
        raise ValueError("as built: struts too thin for the process (no diameter left)")
    factor = np.where(present, new / np.where(present, radii, 1.0), 1.0)
    out = structure.copy()
    out.scatter = structure.scatter * factor
    keys = ("angle", "nominal", "mechanical", "volume", *BENDING, "change", "factor")
    entry = {"surface": surface.to_dict(),
             "table": [{k: float(r[k]) for k in keys if k in r} for r in table]}  # fmt: skip
    return out._noted({"as_built": entry})


def as_built_image(
    structure,
    surface: AsBuilt,
    *,
    shape: int = 96,
    voxel_size: float | None = None,
    periodic: bool = False,
    seed: int = 0,
    field: str = "phase",
):
    """The voxel image of the struts of ``structure`` as built with ``surface`` (see the
    module): ``shape`` voxels along the longest edge of its box (or cubic voxels of
    ``voxel_size``), its periodic cell (``periodic``; the layers then made a whole number
    across the period along the build direction, which must be an axis) or its struts in
    their box, the surfaces of the struts drawn from ``seed``; the joints spheres of the
    largest core of their struts; ``field``: the ``phase`` (uint8, 1 the struts) or the
    ``level_set`` (negative inside). A :class:`~morphogen.image.VoxelImage`."""
    from morphogen.domain import Domain, Grid
    from morphogen.image import VoxelImage

    if field not in FIELDS:
        raise ValueError(f"field: one of {', '.join(FIELDS)}")
    b = surface.direction
    if periodic:
        cell = periodic_cell(structure)
        nodes, struts, vectors = cell.nodes, cell.struts, cell.vectors
        radii = structure.radii[cell.source]
        lower, upper = structure.lower, structure.upper
    else:
        keep = structure.radii > 0
        nodes, struts = structure.nodes, structure.struts[keep]
        vectors = nodes[struts[:, 1]] - nodes[struts[:, 0]]
        radii = structure.radii[keep]
        lower, upper = structure.bounds()
        grow = float(surface.deepest_at(1.0)) + 0.5 * float(surface.layer)
        grow += 2.0 * surface.largest_particle()
        if surface.roughness is not None:
            grow += 4.0 * surface.roughness.sq
        lower, upper = lower - grow, upper + grow
    origin, spacing, dims = _grid(lower, upper, voxel_size, shape)
    layer = float(surface.layer)
    if periodic and layer > 0:
        axis = int(np.argmax(np.abs(b)))
        if not np.isclose(abs(b[axis]), 1.0):
            raise ValueError("as built: a periodic cell is built along one of its axes")
        period = float(upper[axis] - lower[axis])
        layer = period / max(1, round(period / layer))
    core = radii + float(surface.offset)
    if np.any(core <= 0):
        raise ValueError("as built: the offset leaves no core")
    canvas = _Canvas(origin, spacing, dims, periodic, 4.0 * float(spacing.max()))
    band = canvas.band
    axes, lengths = local_axes(vectors)

    def stepped(points):
        if layer <= 0:
            return points
        zb = points @ b
        return points + np.outer((np.floor(zb / layer) + 0.5) * layer - zb, b)

    for k, (pair, v) in enumerate(zip(struts, vectors, strict=True)):
        a = nodes[pair[0]]
        length = lengths[k]
        t, e1, e2 = axes[k, 0], axes[k, 1], axes[k, 2]
        b1, b2 = float(e1 @ b), float(e2 @ b)
        stream = (int(seed), k, 1)  # its particles and beads (its roughness apart)
        field_rng = np.random.default_rng([int(seed), k, 2])
        height, _, reach_h = _height_function(surface, length, core[k], field_rng)
        reach = core[k] + float(surface.sink + surface.dross) + reach_h + band + 0.5 * layer
        ends = np.stack([a, a + v])
        idx, points = canvas.candidates(ends.min(axis=0) - reach, ends.max(axis=0) + reach)
        d = points - a
        s = d @ t
        across = d - np.outer(s, t)
        near = (s >= 0) & (s <= length) & (np.linalg.norm(across, axis=1) <= reach)
        if near.any():
            ds = stepped(points[near]) - a
            rho = np.linalg.norm(ds - np.outer(ds @ t, t), axis=1)
            theta = np.arctan2(across[near] @ e2, across[near] @ e1)
            u = -(b1 * np.cos(theta) + b2 * np.sin(theta))
            level = rho - core[k] - surface.fused_at(u)
            if height is not None:
                level = level - height(s[near], theta)
            canvas.scatter(idx[near], level)
        for place in (_particles, _beads):
            ps, th, dist, pr = place(surface, length, core[k], b1, b2, height, stream)
            if len(pr):
                centres = (a + np.outer(ps, t) + np.outer(dist * np.cos(th), e1)
                           + np.outer(dist * np.sin(th), e2))  # fmt: skip
                canvas.spheres(centres, pr)
    canvas.spheres(nodes, _joint_radii(nodes, struts, core), shift=stepped)
    data = canvas.data
    domain = Domain(size=tuple(spacing * dims), origin=tuple(origin), periodic=bool(periodic))
    grid = Grid(domain, tuple(int(v) for v in dims))
    metadata = {"model": "struts_as_built", "seed": int(seed), "surface": surface.to_dict()}
    if field == "level_set":
        return VoxelImage.from_grid(data, grid, name="level_set", metadata=metadata)
    return VoxelImage.from_grid((data < 0).astype(np.uint8), grid, metadata=metadata)


def as_built_stiffness(
    structure,
    material,
    surface: AsBuilt,
    *,
    units=None,
    shape: int = 96,
    voxel_size: float | None = None,
    seeds=(0,),
    tol: float = 1e-6,
) -> list[dict]:
    """The effective stiffness of the periodic cell of ``structure`` as built with
    ``surface`` (FFT solver on the images of :func:`as_built_image`, the pores void): for
    each of ``seeds``, the relative density of the image, the engineering constants and
    the stiffness (6 x 6)."""
    from morphogen.homogenization import VOID, Material, homogenize
    from morphogen.lattices.analysis import material_values

    young, poisson, _ = material_values(material, units)
    solid = Material(young=young, poisson=poisson)
    out = []
    for seed in seeds:
        image = as_built_image(structure, surface, shape=shape, voxel_size=voxel_size,
                               periodic=True, seed=seed)  # fmt: skip
        res = homogenize(image, {0: VOID, 1: solid}, properties=["stiffness"], tol=tol)
        stiff = res["stiffness.periodic"]
        row = {"seed": int(seed), "density": float(image.data.mean())}
        row.update({k: float(stiff[k]) for k in ("E1", "E2", "E3", "G23", "G31", "G12")})
        row["stiffness"] = np.asarray(stiff["tensor"], dtype=float).tolist()
        out.append(row)
    return out


def _false_position(excess, low, high, tol: float, steps: int) -> float:
    """The root of a rising function ``excess`` between two points ``(x, excess(x))`` around it,
    by the false position (Illinois), within ``tol`` of its value; where a step of the function
    jumps across the root, the point on its nearer side."""
    (lo, f_lo), (hi, f_hi) = low, high
    side = 0
    for _ in range(steps):
        if f_hi - f_lo <= 0:
            break
        x = hi - f_hi * (hi - lo) / (f_hi - f_lo)
        f = excess(x)
        if abs(f) <= tol:
            return float(x)
        if f > 0:
            hi, f_hi = x, f
            if side == 1:
                f_lo *= 0.5
            side = 1
        else:
            lo, f_lo = x, f
            if side == -1:
                f_hi *= 0.5
            side = -1
        if hi - lo <= 1e-9 * max(1.0, abs(hi)):
            break
    return float(hi if abs(f_hi) <= abs(f_lo) else lo)


def offset_for_density(
    structure,
    surface: AsBuilt,
    density: float,
    *,
    shape: int = 96,
    voxel_size: float | None = None,
    seeds=(0,),
    tol: float = 1e-3,
    steps: int = 30,
) -> float:
    """The offset of the cores (:attr:`AsBuilt.offset`) that gives the periodic cell of
    ``structure``, as built with ``surface``, its measured relative ``density``: the mean
    over ``seeds`` of the solid fraction of the images of :func:`as_built_image` (``shape``
    or ``voxel_size``), within ``tol``, found by the false position (Illinois) between the
    offset that leaves the thinnest strut a tenth of its radius and one that passes the
    density. A seed keeps its particles and beads from one offset to the next
    (:func:`_coupled_points`): the solid fraction rises with the offset nearly
    continuously, by the steps of the voxels and by the smallest particle or bead of its
    law where one is added; where such a step jumps across the density, the offset on its
    nearer side."""
    target = float(density)
    if not 0.0 < target < 1.0:
        raise ValueError("offset for density: a relative density in (0, 1)")
    radii = structure.radii[structure.radii > 0]
    if not len(radii):
        raise ValueError("offset for density: a structure with struts")

    def excess(offset: float) -> float:
        built = surface.replace(offset=float(offset))
        images = (as_built_image(structure, built, shape=shape, voxel_size=voxel_size,
                                 periodic=True, seed=int(seed)) for seed in seeds)  # fmt: skip
        return float(np.mean([image.data.mean() for image in images])) - target

    lo, hi = -0.9 * float(radii.min()), max(float(surface.offset), 0.0) + float(radii.max())
    f_lo = excess(lo)
    if f_lo > 0:
        raise ValueError("offset for density: denser than that with the thinnest cores")
    f_hi = excess(hi)
    for _ in range(steps):
        if f_hi >= 0:
            break
        lo, f_lo = hi, f_hi
        hi += float(radii.max())
        f_hi = excess(hi)
    else:
        raise ValueError("offset for density: the density is not reached")
    return _false_position(excess, (lo, f_lo), (hi, f_hi), tol, steps)
