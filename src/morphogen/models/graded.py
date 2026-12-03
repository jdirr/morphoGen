"""Graded structures: a model of the registry whose parameter varies across the domain.

Biological materials grade their structure across their sections (Liu et al. 2017): the
density of the stem of a palm grows from its centre to its periphery, the fibrous vascular
bundles of bamboo grow denser from the interior to the periphery, the tubules of the hoof
wall from its inner face to its outer one, the concentric layers of silica of the spicules
of sponges thin from about 1.5 um near the core to 0.2 um at the periphery, the
microfibrils of a spruce branch turn from about 40 degrees from its axis on its lower side
to almost parallel to it on its upper side (Figs. 7 to 9). The local properties change
gradually or stepwise through the material, or across an interface, often as a power law
``P = P0 z^k`` or an exponential ``P = P0 e^(a z)`` of the distance ``z`` (Fig. 2, p. 472).

**Geometry.** A graded model takes another model (``model``, any of the registry) and one of
its numeric parameters (``parameter``), whose value follows a ``profile`` of a variable
``t`` from 0 to 1: along ``axis``, from the lower face of the box to the upper one; or,
``radial``, away from the axis through the centre of the section normal to ``axis``,
``t = r / radius`` (half the smallest edge of the section by default; ``t = 1`` beyond).
With ``P0`` and ``P1`` the ``values`` at both ends, the profiles are

* ``linear``: ``P0 + (P1 - P0) t``;
* ``power``: ``P0 + (P1 - P0) t^k`` (``exponent`` k), Liu's ``P0 z^k`` when ``P0 = 0``;
* ``exponential``: ``P0 (P1 / P0)^t``, Liu's ``P0 e^(a z)`` with ``a = ln(P1 / P0)``;
* ``steps``: the ``values`` one after another, over steps of equal width;
* ``sigmoid``: ``tanh((t - centre) / width)`` scaled to the values at both ends, an
  interface at ``centre`` across which the value passes from 12 to 88 % of the jump over
  ``2 width`` (a narrow interface).

The domain is cut into ``bands`` slabs (rings) of equal width in ``t``. Each band is a
realization of the model in the whole domain, at the value of the profile at the middle of
the band, restricted to the band: a point takes the phase, and the label, of the
realization of its band (the labels offset band by band). With ``seeds: shared`` every band
has the same seed, derived from that of the realization, so that the models whose random
draws do not depend on the parameter keep their germs, cells and fields from band to band:
the struts of a foam thicken, an excursion of one Gaussian field rises with its threshold,
a lattice or a TPMS keeps its cells, the parameter jumping where the bands meet. With
``independent``, each band has a seed of its own, and the structures of neighbouring
bands are cut where they meet.

**Implicit functions.** With ``phi_k^b`` the function of the phase ``k`` of the band ``b``,
``s_b`` the signed distance to the band (negative in it) and ``d_j`` the distance to the face
``j`` between the bands ``j - 1`` and ``j``::

    phi_k = min( min_b max(phi_k^b, s_b), min_j max(phi_k^(j-1), phi_k^j, d_j - w) )

The first terms keep the phase of each band within the band; the second glue two bands
along their face where both have the phase (``w``: half the width of a band, or less than
the reach), so that a phase that continues across a face has no interface there. The
sign of ``phi_k`` is that of ``phi_k^b`` inside the band ``b``; its zero set is the boundary
of the phase, the faces of the bands where the phase stops at them included.

**Closed forms.** The flexural rigidity of a radially graded section about a diameter,
``E I = pi int_0^R E(r) r^3 dr``, over that of a uniform section of the same radius and
mass, the modulus going as ``E_max (rho / rho_max)^n``::

    EI_graded / EI_uniform = 4 int_0^1 rho(t)^n t^3 dt / (2 int_0^1 rho(t) t dt)^n

(:func:`flexural_rigidity_ratio`; exact for the staircase of the rings), which is
``4 ((k + 2) / 2)^n / (k n + 4)`` for ``rho = rho_max t^k``
(:func:`power_law_rigidity_ratio`) and ``2^(n + 1) / (n + 2)`` for the stem of the palm
*Iriartea gigantea*, whose density grows as the square of the radius: 2.51 for ``n = 2.5``,
the local modulus going as ``r^5`` (Liu et al. 2017, p. 485 and Fig. 14a: about 2.5).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from numbers import Real
from typing import ClassVar

import numpy as np

from morphogen.domain import Domain, Grid
from morphogen.image import VoxelImage
from morphogen.models.base import Microstructure, Model, param, register, register_kind
from morphogen.models.implicit import band_of
from morphogen.models.planar import plane_axes
from morphogen.seeding import SeedLike, make_rng, seed_from_description

PROFILES = ("linear", "power", "exponential", "steps", "sigmoid")
#: How the bands are seeded: one seed for all of them, or one each
SEEDS = ("shared", "independent")
#: The kinds of the parameters that a gradient varies: numbers (a vector as one value along
#: the three axes, a distribution as a constant)
GRADED_KINDS = ("float", "fraction", "vector", "distribution")
#: The bands of a gradient by default (the steps: one band each)
BANDS = 8
#: The most bands (each one a realization of the model in the whole domain)
MAX_BANDS = 256
#: Panels of 8 Gauss-Legendre nodes of the quadratures of radial profiles
_PANELS = 64
#: Voxels times bands up to which each band is evaluated on the whole grid of an image
#: (beyond, the bands that evaluate any grid are evaluated plane by plane)
_WHOLE = 1 << 22


# ----------------------------------------------------------------------------------------
# Profiles and closed forms


def profile_values(
    profile: str,
    values,
    t,
    *,
    exponent: float = 2.0,
    centre: float = 0.5,
    width: float = 0.1,
) -> np.ndarray:
    """The values of a ``profile`` of the variable ``t`` (from 0 to 1; clipped there), ``values``
    the values at ``t = 0`` and ``t = 1`` (``steps``: the value of each step, the steps of
    equal width): ``linear``, ``power`` (``P0 + (P1 - P0) t^exponent``), ``exponential``
    (``P0 (P1 / P0)^t``), ``steps`` or ``sigmoid`` (``tanh((t - centre) / width)`` scaled to
    ``P0`` and ``P1`` at the ends)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    v = np.asarray(values, dtype=float).reshape(-1)
    if profile == "steps":
        k = np.minimum((t * len(v)).astype(np.int64), len(v) - 1)
        return v[k]
    if profile not in PROFILES:
        raise ValueError(f"profile: one of {', '.join(PROFILES)}, got {profile!r}")
    if len(v) != 2:
        raise ValueError(f"values: the values at t = 0 and t = 1 for the {profile} profile")
    p0, p1 = float(v[0]), float(v[1])
    if profile == "exponential":
        if not p0 * p1 > 0.0:
            raise ValueError("values: an exponential profile joins two values of one sign")
        return p0 * (p1 / p0) ** t
    if profile == "linear":
        s = t
    elif profile == "power":
        s = t ** float(exponent)
    else:  # sigmoid, scaled to the values at both ends
        g0 = math.tanh(-float(centre) / float(width))
        g1 = math.tanh((1.0 - float(centre)) / float(width))
        s = (np.tanh((t - float(centre)) / float(width)) - g0) / (g1 - g0)
    return p0 + (p1 - p0) * s


def flexural_rigidity_ratio(density, exponent: float = 2.5, *, edges=None) -> float:
    """The flexural rigidity of a circular section whose density varies along the radius,
    over that of a uniform section of the same radius and mass, the modulus going as the
    density to the power ``exponent`` (``E = E_max (rho / rho_max)^n``)::

        4 int_0^1 rho^n t^3 dt / (2 int_0^1 rho t dt)^n,  t = r / R

    ``density`` is a function of ``t`` (integrated by Gauss-Legendre over 64 panels of 8
    nodes), or the densities of rings, of equal widths in ``t`` or between ``edges`` (from
    0 to 1): a staircase, whose integrals are exact."""
    n = float(exponent)
    if callable(density):
        x, w = np.polynomial.legendre.leggauss(8)
        lower = np.arange(_PANELS) / _PANELS
        t = (lower[:, None] + 0.5 * (x[None, :] + 1.0) / _PANELS).ravel()
        weights = np.tile(0.5 * w / _PANELS, _PANELS)
        rho = np.asarray(density(t), dtype=float).reshape(t.shape)
        if np.any(rho < 0.0) or not np.all(np.isfinite(rho)):
            raise ValueError("density: finite and non-negative")
        bending = 4.0 * float(np.sum(weights * rho**n * t**3))
        mass = 2.0 * float(np.sum(weights * rho * t))
    else:
        rho = np.asarray(density, dtype=float).reshape(-1)
        if not len(rho) or np.any(rho < 0.0) or not np.all(np.isfinite(rho)):
            raise ValueError("density: one finite and non-negative density per ring at least")
        e = np.linspace(0.0, 1.0, len(rho) + 1) if edges is None else np.asarray(edges, float)
        if e.shape != (len(rho) + 1,) or np.any(np.diff(e) <= 0) or e[0] != 0.0 or e[-1] != 1.0:
            raise ValueError("edges: the radii of the rings in units of R, from 0 to 1, rising")
        bending = float(np.sum(rho**n * (e[1:] ** 4 - e[:-1] ** 4)))
        mass = float(np.sum(rho * (e[1:] ** 2 - e[:-1] ** 2)))
    if not mass > 0.0:
        raise ValueError("density: a section of some mass")
    return bending / mass**n


def power_law_rigidity_ratio(exponent: float = 2.5, density_exponent: float = 2.0) -> float:
    """:func:`flexural_rigidity_ratio` of the density ``rho_max (r / R)^k`` (``k``:
    ``density_exponent``) in closed form, ``4 ((k + 2) / 2)^n / (k n + 4)``: ``2^(n + 1) /
    (n + 2)`` for the stem of the palm (``k = 2``), 2.51 for ``n = 2.5`` and 2 for
    ``n = 2``."""
    n, k = float(exponent), float(density_exponent)
    if not (n > 0.0 and k >= 0.0):
        raise ValueError("a positive exponent of the modulus, a non-negative one of the density")
    return 4.0 * ((k + 2.0) / 2.0) ** n / (k * n + 4.0)


def _disc_area(rho: float, a: float, b: float) -> float:
    """The area of the disc of radius ``rho`` centred in the rectangle ``[-a, a] x [-b,
    b]``, within it."""
    if rho <= 0.0:
        return 0.0

    def primitive(x: float) -> float:  # int_0^x sqrt(rho^2 - s^2) ds
        x = min(max(x, 0.0), rho)
        return 0.5 * (x * math.sqrt(max(rho * rho - x * x, 0.0)) + rho * rho * math.asin(x / rho))

    x1 = min(math.sqrt(max(rho * rho - b * b, 0.0)), a)  # the circle above |y| = b before x1
    x2 = min(rho, a)
    return 4.0 * (b * x1 + primitive(x2) - primitive(x1))


def _ring_shares(radii, a: float, b: float) -> np.ndarray:
    """The shares of the rectangle ``[-a, a] x [-b, b]`` of the rings between ``radii``
    (from 0 outward), the last one unbounded."""
    areas = np.array([_disc_area(float(r), a, b) for r in radii[:-1]] + [4.0 * a * b])
    return np.diff(areas) / (4.0 * a * b)


def _expected_volume_fraction(model: Model, domain: Domain | None) -> float | None:
    """The expected fraction of the phase 1 of a model: that of its theory, or its
    ``volume_fraction``, which some models reach on each realization (None when neither
    is known)."""
    try:
        theory = model.theory(domain)
    except (ValueError, NotImplementedError):
        theory = {}
    value = theory.get("volume_fraction")
    if value is None:
        value = getattr(model, "volume_fraction", None)
    return float(value) if isinstance(value, Real) else None


def _fractions_of(micro: Microstructure) -> dict[int, float] | None:
    """The fractions of the phases of the realization of a band: its own exact fractions in
    the whole domain when it gives them, else the expected ones of its model (two phases);
    None when neither is known."""
    own = getattr(micro, "phase_fractions", None)
    if callable(own):
        try:
            return {int(k): float(v) for k, v in own().items()}
        except NotImplementedError:
            pass
    if micro.model is None or micro.implicit_phases() != [0, 1]:
        return None
    value = _expected_volume_fraction(micro.model, micro.domain)
    return None if value is None else {0: 1.0 - value, 1: value}


def _phases_of(micro: Microstructure, points: np.ndarray) -> np.ndarray:
    """The phases of a structure at points: by its point queries, its phase 1 (two phases),
    or the least of the functions of its phases."""
    phases_at = getattr(micro, "phases_at", None)
    if callable(phases_at):
        return np.asarray(phases_at(points), dtype=np.uint8)
    if micro.implicit_phases() == [0, 1]:
        try:
            return np.asarray(micro.contains(points), dtype=bool).astype(np.uint8)
        except NotImplementedError:
            pass
    values = micro.phase_level_sets_at(points)
    keys = sorted(values)
    stack = np.stack([np.asarray(values[k], dtype=float) for k in keys])
    return np.asarray(keys, dtype=np.uint8)[np.argmin(stack, axis=0)]


def _label_count(micro: Microstructure) -> int | None:
    """The labels of a structure (an upper bound of its largest label, plus one), None when
    it has none or they cannot be counted."""
    if not micro.has_labels:
        return None
    count = getattr(micro, "n_labels", None)
    if count is not None:
        return int(count)
    orientations = getattr(micro, "orientations", None)
    if orientations is not None:  # one per label
        return len(np.asarray(orientations).reshape(-1, 3))
    for name in ("matrix", "inner"):  # inclusions in a matrix, anisotropic structures
        part = getattr(micro, name, None)
        if isinstance(part, Microstructure):
            return _label_count(part)
    counts = [int(getattr(micro, k)) for k in ("n_cells", "n_grains") if hasattr(micro, k)]
    phases = getattr(micro, "cell_phases", None)
    if phases is not None:
        counts.append(len(phases))
    cells = getattr(micro, "cell_labels", None)
    if cells is not None and np.size(cells):
        counts.append(int(np.max(cells)) + 1)
    return max(counts) if counts else None


def _plane(grid: Grid, axis: int, index: int) -> Grid:
    """The cells ``index`` of a grid along ``axis`` as a grid one cell thick whose centres
    are those of the cells bit for bit (as the planes of the sections,
    :func:`morphogen.viz.sections.plane_grid`): a structure that evaluates the centres of
    the grids it is given gives on it the slice of its image on the whole grid."""
    if grid.shape[axis] == 1:
        return grid
    centre = float(grid.centers(axis)[index])
    t = float(grid.spacing[axis])
    half = 0.5 * t
    lower = centre - half
    for _ in range(8):
        got = lower + half
        if got == centre:
            break
        lower = math.nextafter(lower, math.inf if got < centre else -math.inf)
    d = grid.domain
    origin, size, shape = list(d.origin), list(d.size), list(grid.shape)
    origin[axis], size[axis], shape[axis] = lower, t, 1
    return Grid(Domain(size=size, origin=origin, periodic=d.periodic, unit=d.unit), tuple(shape))


def _pointwise(micro: Microstructure) -> bool:
    """Whether a structure evaluates exactly the centres of the grids it is given (those
    of :mod:`morphogen.viz.sections`, whose sections are sampled on their planes)."""
    from morphogen.viz.sections import _pointwise as sampled_on_planes

    return bool(sampled_on_planes(micro))


class _Combination:
    """The function of a phase of a graded structure from those of its bands, added in
    increasing order (``+inf`` where a band has not the phase; see the module): the phase of
    each band within the band, glued to that of the band before it along their face, and
    the last band to the first across the faces of a periodic box; clipped to ``[-reach,
    reach]``."""

    def __init__(self, structure: GradedStructure, coordinate, reach: float, shape) -> None:
        self.structure = structure
        self.coordinate = coordinate
        self.reach = float(reach)
        self.w = min(0.5 * structure._width, self.reach)
        self.phi = np.full(shape, np.inf)
        self.previous: tuple[int, np.ndarray] | None = None
        self.first: np.ndarray | None = None

    def _glue(self, j: int, below: np.ndarray, above: np.ndarray) -> None:
        d = self.structure._face_distance(j, self.coordinate)
        np.minimum(self.phi, np.maximum(np.maximum(below, above), d - self.w), out=self.phi)

    def add(self, b: int, f: np.ndarray) -> None:
        signed = self.structure._signed(b, self.coordinate)
        np.minimum(self.phi, np.maximum(f, signed), out=self.phi)
        if self.previous is not None and self.previous[0] == b - 1:
            self._glue(b, self.previous[1], f)
        if b == 0:
            self.first = f
        self.previous = (b, f)

    def result(self) -> np.ndarray:
        s = self.structure
        last = s.n_bands - 1
        wrap = not s.radial and s.domain.periodic and last > 0
        done = self.previous is not None and self.previous[0] == last
        if wrap and done and self.first is not None:
            self._glue(0, self.previous[1], self.first)
        return np.clip(self.phi, -self.reach, self.reach)


# ----------------------------------------------------------------------------------------
# Realizations


@register_kind
class GradedStructure(Microstructure):
    """A graded structure (:class:`Graded`): the realizations of its ``bands``, slabs along
    ``axis`` or rings around it (``radial``, out to ``radius``), each the model at its value
    of the graded ``parameter`` (``values``, one per band), restricted to its band.

    Phases: those of the realization of the band of each point; labels (when the bands
    have them): those of the band, offset by the labels of the bands before it; the
    ``orientations`` and ``cell_phases`` of the labels, those of the bands one after
    another."""

    kind = "graded"

    def __init__(
        self,
        domain,
        bands,
        axis=2,
        radial=False,
        radius=None,
        parameter="",
        values=None,
        **kwargs,
    ):
        super().__init__(domain, **kwargs)
        self.bands = list(bands)
        n = len(self.bands)
        if n < 1:
            raise ValueError("graded: one band at least")
        self.axis = int(axis)
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        self.radial = bool(radial)
        self._u, self._v = plane_axes(self.axis)
        lengths = np.asarray(domain.lengths, dtype=float)
        if radius is None:
            radius = 0.5 * min(lengths[self._u], lengths[self._v])
        self.radius = float(radius)
        if not self.radius > 0.0:
            raise ValueError("radius: positive")
        self.parameter = str(parameter)
        self.values = (
            np.full(n, np.nan) if values is None else np.asarray(values, float).reshape(-1)
        )
        if len(self.values) != n:
            raise ValueError("values: one value per band")
        lower = np.asarray(domain.lower, dtype=float)
        if self.radial:
            self._edges = self.radius * np.arange(n + 1) / n
            self._centre = lower[[self._u, self._v]] + 0.5 * lengths[[self._u, self._v]]
            self._width = self.radius / n
        else:
            self._edges = lower[self.axis] + lengths[self.axis] * np.arange(n + 1) / n
            self._width = float(lengths[self.axis]) / n
        self._counts: list[int | None] | None = None

    @property
    def phase_names(self) -> dict[int, str]:
        return self.model.active_phases() if self.model is not None else super().phase_names

    @property
    def n_bands(self) -> int:
        return len(self.bands)

    def band_edges(self) -> np.ndarray:
        """The faces of the bands: their coordinates along the axis, or their radii (the
        first band from the lower face or the axis, the last to the upper face or beyond
        the radius)."""
        return self._edges.copy()

    def band_shares(self) -> np.ndarray:
        """The shares of the domain of the bands: equal slabs, or the rings of the section
        (exactly; the last one with the corners beyond the radius)."""
        n = self.n_bands
        if not self.radial:
            return np.full(n, 1.0 / n)
        lengths = self.domain.lengths
        return _ring_shares(self._edges, 0.5 * lengths[self._u], 0.5 * lengths[self._v])

    # -- the coordinate of the gradient --------------------------------------------------

    def _wrapped(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Coordinates along ``axis`` brought into a periodic box (those in it unchanged)."""
        d = self.domain
        x = np.asarray(x, dtype=float)
        if not d.periodic:
            return x
        lo, ln = float(d.lower[axis]), float(d.lengths[axis])
        out = (x < lo) | (x >= lo + ln)
        if not np.any(out):
            return x
        w = lo + np.mod(x - lo, ln)
        return np.where(out, np.where(w >= lo + ln, lo, w), x)

    def _point_coordinate(self, points: np.ndarray) -> np.ndarray:
        """The coordinate along the axis, or the distance to it, of points."""
        if not self.radial:
            return self._wrapped(points[:, self.axis], self.axis)
        cu = self._wrapped(points[:, self._u], self._u) - self._centre[0]
        cv = self._wrapped(points[:, self._v], self._v) - self._centre[1]
        return np.hypot(cu, cv)

    def _grid_coordinate(self, grid: Grid) -> np.ndarray:
        """That coordinate at the centres of the voxels of a grid, broadcastable to its
        shape (a column along the axis, or a plane across it)."""
        if not self.radial:
            x = self._wrapped(grid.centers(self.axis), self.axis)
            shape = [1, 1, 1]
            shape[self.axis] = len(x)
            return x.reshape(shape)
        cu = self._wrapped(grid.centers(self._u), self._u) - self._centre[0]
        cv = self._wrapped(grid.centers(self._v), self._v) - self._centre[1]
        return np.expand_dims(np.hypot(cu[:, None], cv[None, :]), self.axis)

    def _band_of(self, coordinate: np.ndarray) -> np.ndarray:
        return np.searchsorted(self._edges[1:-1], coordinate, side="right")

    def band_at(self, points) -> np.ndarray:
        """The band of each point (rows of ``points``)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self._band_of(self._point_coordinate(pts))

    def _signed(self, b: int, coordinate: np.ndarray) -> np.ndarray:
        """The signed distance to the band ``b`` (negative in it): to the slab between its
        faces (an arc of the circle of a periodic axis), or to its ring; the first and last
        bands unbounded beyond the faces of the box and the radius."""
        n = self.n_bands
        if n == 1:
            return np.full(np.shape(coordinate), -np.inf)
        e = self._edges
        if self.radial or not self.domain.periodic:
            lo = -np.inf if b == 0 else e[b]
            hi = np.inf if b == n - 1 else e[b + 1]
            return np.maximum(lo - coordinate, coordinate - hi)
        period = float(self.domain.lengths[self.axis])
        middle = 0.5 * (e[b] + e[b + 1])
        d = np.abs(np.mod(coordinate - middle + 0.5 * period, period) - 0.5 * period)
        return d - 0.5 * (e[b + 1] - e[b])

    def _face_distance(self, j: int, coordinate: np.ndarray) -> np.ndarray:
        """The distance to the face ``j`` between the bands ``j - 1`` and ``j`` (the face 0 of
        a periodic box between the last band and the first)."""
        e = float(self._edges[j])
        if not self.radial and self.domain.periodic:
            period = float(self.domain.lengths[self.axis])
            return np.abs(np.mod(coordinate - e + 0.5 * period, period) - 0.5 * period)
        return np.abs(coordinate - e)

    # -- the phases and their functions ----------------------------------------------------

    def implicit_phases(self) -> list[int]:
        phases: set[int] = set()
        for band in self.bands:
            phases |= set(band.implicit_phases())
        return sorted(phases)

    def _binary(self) -> bool:
        """Whether every band has the phases 0 and 1 only (one function, that of phase 1)."""
        return all(band.implicit_phases() == [0, 1] for band in self.bands)

    @property
    def lipschitz(self) -> float:
        return max([1.0] + [float(getattr(b, "lipschitz", 1.0)) for b in self.bands])

    def phases_at(self, points) -> np.ndarray:
        """The phases of points (uint8): those of the realizations of their bands."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        band = self.band_at(pts)
        out = np.zeros(len(pts), dtype=np.uint8)
        for b in np.unique(band):
            inside = band == b
            out[inside] = _phases_of(self.bands[int(b)], pts[inside])
        return out

    def contains(self, points) -> np.ndarray:
        return self.phases_at(points) == 1

    def phase_level_sets_at(self, points, reach: float = np.inf) -> dict[int, np.ndarray]:
        """The functions of the phases at points (see the module), from those of the bands
        within ``reach`` of each point, clipped to ``[-reach, reach]``; two phases: ``{0:
        -phi, 1: phi}``. NotImplementedError when a band has no point-wise functions."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        reach = float(reach)
        coordinate = self._point_coordinate(pts)
        binary = self._binary()
        wanted = [1] if binary else self.implicit_phases()
        combined = {k: _Combination(self, coordinate, reach, (len(pts),)) for k in wanted}
        for b, band in enumerate(self.bands):
            near = self._signed(b, coordinate) < reach
            if not np.any(near):
                continue
            values = band.phase_level_sets_at(pts[near], reach)
            for k in wanted:
                f = np.full(len(pts), np.inf)
                if k in values:
                    f[near] = np.asarray(values[k], dtype=float)
                combined[k].add(b, f)
        out = {k: c.result() for k, c in combined.items()}
        if binary:
            return {0: -out[1], 1: out[1]}
        return out

    def level_set_at(self, points, reach: float = np.inf) -> np.ndarray:
        """The function of phase 1 at points (:meth:`phase_level_sets_at`)."""
        if 1 not in self.implicit_phases():
            raise NotImplementedError("graded: no phase 1")
        return self.phase_level_sets_at(points, reach)[1]

    # -- grids -------------------------------------------------------------------------------

    def _plane_axis(self) -> int:
        """The axis of the planes in which the bands are evaluated: that of the gradient,
        or the second axis of the section of the rings (not x: the kernels of the images
        share their work along x)."""
        return self._v if self.radial else self.axis

    def _band_values(self, b: int, what: str, grid: Grid, phase: int) -> np.ndarray:
        band = self.bands[b]
        if what == "phase":
            return np.asarray(band.voxelize(grid=grid).data)
        if what == "label":
            labels = np.asarray(band.labels(grid=grid).data, dtype=np.int64)
            return np.where(labels >= 0, labels + self._offsets()[b], labels)
        if phase not in band.implicit_phases():
            return np.full(grid.shape, np.inf)
        return np.asarray(band.phase_level_set(phase, grid=grid).data, dtype=float)

    def _chunk(self, grid: Grid, what: str, phase: int, clip: float, dtype) -> np.ndarray:
        """``what`` on a grid: the phases or labels of the band of each voxel, or the
        function of ``phase`` from the bands within ``clip`` of the voxels."""
        coordinate = self._grid_coordinate(grid)
        if what == "function":
            combined = _Combination(self, coordinate, clip, grid.shape)
            for b in range(self.n_bands):
                if np.any(self._signed(b, coordinate) < clip):
                    combined.add(b, self._band_values(b, what, grid, phase))
            return combined.result()
        band = self._band_of(coordinate)  # (broadcastable to the grid)
        present = np.unique(band)
        if len(present) == 1:
            return self._band_values(int(present[0]), what, grid, phase).astype(dtype, copy=False)
        out = np.zeros(grid.shape, dtype=dtype)
        for b in present:
            values = self._band_values(int(b), what, grid, phase)
            np.copyto(out, values, casting="unsafe", where=band == b)
        return out

    def _on_grid(self, grid: Grid, what: str, phase: int = 1) -> np.ndarray:
        """The phases (``phase``), the labels (``label``) or the function of a phase
        (``function``) at the centres of the voxels of a grid, each band evaluated on the
        whole grid, its values kept in the band. On large grids, bands that evaluate the
        centres of any grid (:mod:`morphogen.viz.sections`) are evaluated plane by plane,
        each on the planes of its band (and within the band of the grid of them, for the
        functions): the same values, one band per plane along an axis and little memory
        for the functions. The functions are clipped to the band of the grid or of its
        planes, the smaller (the bands clip theirs to the bands of the grids they are
        given)."""
        dtype = {"phase": np.uint8, "label": np.int32, "function": np.float64}[what]
        p = self._plane_axis()
        clip = 0.0
        if what == "function":
            clip = min(band_of(grid), band_of(_plane(grid, p, 0)))
        planes = grid.n_voxels * self.n_bands > _WHOLE and (what == "function" or not self.radial)
        if not planes or not all(_pointwise(b) for b in self.bands):
            return self._chunk(grid, what, phase, clip, dtype).astype(dtype, copy=False)
        out = np.empty(grid.shape, dtype=dtype)
        for i in range(grid.shape[p]):
            index = [slice(None)] * 3
            index[p] = slice(i, i + 1)
            out[tuple(index)] = self._chunk(_plane(grid, p, i), what, phase, clip, dtype)
        return out

    def voxelize(self, shape=None, *, voxel_size=None, grid: Grid | None = None, supersampling=1):
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        ss = int(supersampling)
        if ss == 1:
            data = self._on_grid(grid, "phase")
            return VoxelImage.from_grid(data, grid, name="phase", metadata=self.image_metadata())
        if not 1 <= ss <= 6:
            raise ValueError("supersampling must be an integer between 1 and 6")
        fine = Grid(grid.domain, tuple(int(n) * ss for n in grid.shape))
        ph = (self._on_grid(fine, "phase") == 1).astype(np.float32)
        nx, ny, nz = (int(n) for n in grid.shape)
        data = ph.reshape(nx, ss, ny, ss, nz, ss).mean(axis=(1, 3, 5), dtype=np.float32)
        return VoxelImage.from_grid(data, grid, name="fraction", metadata=self.image_metadata())

    def phase_level_set(
        self, phase: int, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> VoxelImage:
        """The function of a phase at the centres of the voxels of a grid, clipped to its
        band (see :meth:`phase_level_sets_at`)."""
        phase = int(phase)
        if phase not in self.implicit_phases():
            raise ValueError(f"phase {phase}: the phases are {self.implicit_phases()}")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        if self._binary():
            data = self._on_grid(grid, "function", 1)
            data = -data if phase == 0 else data
        else:
            data = self._on_grid(grid, "function", phase)
        return VoxelImage.from_grid(
            data.astype(np.float32), grid, name="level_set", metadata=self.image_metadata()
        )

    def level_set(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """The function of phase 1 on a grid."""
        if 1 not in self.implicit_phases():
            raise NotImplementedError("graded: no phase 1")
        return self.phase_level_set(1, shape, voxel_size=voxel_size, grid=grid)

    # -- labels ------------------------------------------------------------------------------

    def _label_counts(self) -> list[int | None]:
        if self._counts is None:
            self._counts = [_label_count(b) for b in self.bands]
        return self._counts

    def _offsets(self) -> np.ndarray:
        counts = self._label_counts()
        return np.concatenate([[0], np.cumsum(counts[:-1])]).astype(np.int64)

    @property
    def has_labels(self) -> bool:
        return all(c is not None for c in self._label_counts())

    @property
    def n_labels(self) -> int:
        """The labels of the bands, one after another."""
        return int(sum(c or 0 for c in self._label_counts()))

    def labels(self, shape=None, *, voxel_size=None, grid: Grid | None = None) -> VoxelImage:
        """Image of the labels (int32): those of the band of each voxel, offset by the
        labels of the bands before it."""
        if not self.has_labels:
            raise NotImplementedError("graded: the bands have no labels")
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        data = self._on_grid(grid, "label")
        return VoxelImage.from_grid(data, grid, name="cell", metadata=self.image_metadata())

    def _concatenated(self, name: str) -> np.ndarray | None:
        """An attribute of the labels of the bands (one row per label), one band after
        another; None unless every band has it."""
        if not self.has_labels:
            return None
        parts = []
        for band, count in zip(self.bands, self._label_counts(), strict=True):
            value = getattr(band, name, None)
            if value is None or len(np.asarray(value)) != count:
                return None
            parts.append(np.asarray(value))
        return np.concatenate(parts)

    @property
    def orientations(self) -> np.ndarray | None:
        """The orientations (Bunge angles) of the labels, those of the bands."""
        return self._concatenated("orientations")

    @property
    def cell_phases(self) -> np.ndarray | None:
        """The phase of each label, those of the bands."""
        return self._concatenated("cell_phases")

    # -- measures --------------------------------------------------------------------------

    def phase_fractions(self) -> dict[int, float]:
        """The fractions of the phases: the sum over the bands of their shares of the domain
        times the fractions of their realizations, those of the whole domain when the
        realizations give them exactly (tubules, wood cells...), else those expected of
        their models (two phases: the volume fraction of the theory). No structure gives
        its fractions in a part of the domain: these are the fractions of the bands within
        their statistical fluctuations. NotImplementedError when a band has neither."""
        shares = self.band_shares()
        total: dict[int, float] = {}
        for b, band in enumerate(self.bands):
            fractions = _fractions_of(band)
            if fractions is None:
                raise NotImplementedError(
                    f"graded: the fractions of the band {b} ({band.kind}) are not known"
                )
            for k, v in fractions.items():
                total[k] = total.get(k, 0.0) + float(shares[b]) * v
        return {k: total[k] for k in sorted(total)}

    def band_fractions(
        self, shape=None, *, voxel_size=None, grid: Grid | None = None
    ) -> dict[int, np.ndarray]:
        """The fractions of each phase in each band, measured on the voxels of a grid:
        ``{phase: one fraction per band}`` (radial: the rings within the radius, the corners
        beyond it left out)."""
        grid = self.grid(shape, voxel_size=voxel_size, grid=grid)
        image = np.asarray(self.voxelize(grid=grid).data)
        coordinate = np.broadcast_to(self._grid_coordinate(grid), grid.shape)
        band = self._band_of(coordinate)
        inside = coordinate < self.radius if self.radial else np.ones(grid.shape, dtype=bool)
        phases = self.implicit_phases()
        out = {k: np.full(self.n_bands, np.nan) for k in phases}
        for b in range(self.n_bands):
            voxels = image[(band == b) & inside]
            if voxels.size:
                for k in phases:
                    out[k][b] = float(np.mean(voxels == k))
        return out

    def bending_gain(
        self,
        exponent: float = 2.5,
        densities=None,
        shape=None,
        *,
        voxel_size=None,
        grid: Grid | None = None,
    ) -> float:
        """The flexural rigidity of a radially graded section over that of a uniform one of
        the same radius and mass (:func:`flexural_rigidity_ratio`), the modulus of each ring
        going as its density to the power ``exponent``: ``densities``, one per ring, or the
        fractions of phase 1 of the rings measured on the voxels of a grid
        (:meth:`band_fractions`)."""
        if not self.radial:
            raise ValueError("bending_gain: a radial gradient (rings)")
        if densities is None:
            if shape is None and voxel_size is None and grid is None:
                shape = 128
            densities = self.band_fractions(shape, voxel_size=voxel_size, grid=grid)[1]
        return flexural_rigidity_ratio(np.asarray(densities, dtype=float), exponent)

    def statistics(self) -> dict:
        """The bands: their number, the value of the parameter in each, their shares of the
        domain and the fractions of phase 1 of their realizations (:meth:`phase_fractions`;
        None when unknown)."""
        fractions = [_fractions_of(b) for b in self.bands]
        return {
            "bands": self.n_bands,
            "parameter": self.parameter,
            "values": self.values.tolist(),
            "shares": self.band_shares().tolist(),
            "fractions": [None if f is None else f.get(1, 0.0) for f in fractions],
        }

    # -- description -----------------------------------------------------------------------

    def summary(self) -> dict:
        name = self.parameter or "value"
        return {
            "bands": self.n_bands,
            f"{name}_first": float(self.values[0]),
            f"{name}_last": float(self.values[-1]),
        }

    def _geometry(self) -> dict:
        return {
            "axis": self.axis,
            "radial": self.radial,
            "radius": self.radius,
            "parameter": self.parameter,
            "values": self.values.tolist(),
            "bands": [b.to_dict() for b in self.bands],
        }

    @classmethod
    def _from_geometry(cls, domain, geometry, **kwargs):
        g = geometry
        bands = [Microstructure.from_dict(b) for b in g["bands"]]
        return cls(domain, bands, g.get("axis", 2), g.get("radial", False), g.get("radius"),
                   g.get("parameter", ""), g.get("values"), **kwargs)  # fmt: skip


# ----------------------------------------------------------------------------------------
# Model


def _band_seeds(rng, seed_info, n: int, shared: bool) -> list:
    """The seeds of the bands, derived from that of the realization: one for all of them
    (shared), or one each."""
    count = 1 if shared else n
    if seed_info is not None:
        children = list(seed_from_description(seed_info).spawn(count))
    else:
        children = [g.bit_generator.seed_seq for g in rng.spawn(count)]
    return children * n if shared else children


@register
@dataclass(frozen=True)
class Graded(Model):
    """A model whose numeric parameter varies across the domain, along an axis or along
    the radius: the functional gradients of biological materials (Liu et al. 2017), each
    band a realization of the model at its value (see :mod:`morphogen.models.graded`)."""

    name = "graded"
    phases: ClassVar[dict[int, str]] = {0: "phase 0 of the model", 1: "phase 1 of the model"}

    model: Model = param(
        doc="The model graded: a mapping with a 'type' key and its parameters", kind="model"
    )
    parameter: str = param(
        doc="The parameter of the model that varies: one of its numbers (a vector as one "
        "value along the three axes, a distribution as a constant)",
        kind="str",
    )
    values: tuple[float, ...] = param(
        doc="The values of the parameter at t = 0 and t = 1, or the value of each step (steps)",
        kind="floats",
    )
    profile: str = param(
        "linear",
        doc="linear, power (P0 + (P1 - P0) t^exponent), exponential (P0 (P1 / P0)^t), steps "
        "(the values one after another) or sigmoid (an interface at 'centre' of 'width')",
        kind="str",
    )
    exponent: float = param(2.0, doc="power: the exponent of t")
    centre: float = param(0.5, doc="sigmoid: the place of the interface, in t (0 to 1)")
    width: float = param(
        0.1, doc="sigmoid: the width of the interface, in t: tanh((t - centre) / width)"
    )
    bands: int | None = param(
        None,
        doc="Slabs (or rings) of equal widths in t, each a realization of the model at the "
        "value of the profile at its middle (default 8; steps: one per value)",
        kind="int",
    )
    axis: int = param(
        2,
        doc="Axis of the gradient, t from 0 at the lower face to 1 at the upper face; radial: "
        "the axis of the rings (0: x, 1: y, 2: z)",
        kind="int",
    )
    radial: bool = param(
        False,
        doc="Rings around the axis through the centre of the section: t = r / radius",
        kind="bool",
    )
    radius: float | None = param(
        None,
        doc="radial: the radius at t = 1 (default: half the smallest edge of the section); "
        "beyond it, the last band",
        unit="length",
    )
    seeds: str = param(
        "shared",
        doc="shared: one seed for all the bands (the same germs, cells or fields where the "
        "parameter does not change them); independent: a seed for each band",
        kind="str",
    )

    def _validate(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError(f"profile: one of {', '.join(PROFILES)}, got {self.profile!r}")
        if self.seeds not in SEEDS:
            raise ValueError(f"seeds: one of {', '.join(SEEDS)}, got {self.seeds!r}")
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        values = tuple(self.values)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("values: finite numbers")
        if self.profile == "steps":
            if len(values) < 2:
                raise ValueError("values: two steps at least")
            if self.bands is not None and self.bands != len(values):
                raise ValueError("bands: one band per step (leave it out for steps)")
        elif len(values) != 2:
            raise ValueError(f"values: the values at t = 0 and t = 1 ({self.profile} profile)")
        if self.profile == "exponential" and not values[0] * values[1] > 0.0:
            raise ValueError("values: an exponential profile joins two values of one sign")
        if self.profile == "power" and not (math.isfinite(self.exponent) and self.exponent > 0):
            raise ValueError("exponent: positive")
        if self.profile == "sigmoid":
            if not 0.0 <= self.centre <= 1.0:
                raise ValueError("centre: in [0, 1]")
            if not (math.isfinite(self.width) and self.width > 0.0):
                raise ValueError("width: positive")
        if self.bands is not None and not 2 <= self.bands <= MAX_BANDS:
            raise ValueError(f"bands: from 2 to {MAX_BANDS}")
        if self.radius is not None:
            if not self.radial:
                raise ValueError("radius: the radius of a radial gradient (radial: true)")
            if not (math.isfinite(self.radius) and self.radius > 0.0):
                raise ValueError("radius: positive")
        self._check_parameter()
        models = []
        for b, value in enumerate(self.band_values()):
            try:
                models.append(dataclasses.replace(self.model, **{self.parameter: float(value)}))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"values: the band {b} ({self.parameter} = {value:.6g}): {exc}"
                ) from None
        object.__setattr__(self, "_models", tuple(models))

    def _check_parameter(self) -> None:
        kinds = {p["name"]: p["kind"] for p in type(self.model).parameters()}
        numeric = [k for k, kind in kinds.items() if kind in GRADED_KINDS]
        if self.parameter not in kinds:
            raise ValueError(
                f"parameter: {self.parameter!r} is not a parameter of the model "
                f"{self.model.name!r} (its numbers: {', '.join(numeric)})"
            )
        kind = kinds[self.parameter]
        if kind not in GRADED_KINDS:
            raise ValueError(
                f"parameter: {self.parameter!r} is a {kind} parameter of the model "
                f"{self.model.name!r}; a gradient varies a number ({', '.join(numeric)})"
            )
        current = getattr(self.model, self.parameter)
        if kind == "distribution" and current is not None and not current.is_constant:
            raise ValueError(
                f"parameter: {self.parameter!r} is a distribution of the model, graded as a "
                "constant; give the model a constant (a number)"
            )
        if kind == "vector" and np.ndim(current) and len(set(np.ravel(current))) > 1:
            raise ValueError(
                f"parameter: {self.parameter!r} is graded as one value along the three axes; "
                "give the model one value"
            )

    # -- the bands -------------------------------------------------------------------------

    @property
    def n_bands(self) -> int:
        if self.bands is not None:
            return int(self.bands)
        return len(self.values) if self.profile == "steps" else BANDS

    def profile_at(self, t) -> np.ndarray:
        """The value of the parameter at ``t`` (from 0 to 1)."""
        return profile_values(self.profile, self.values, t, exponent=self.exponent,
                              centre=self.centre, width=self.width)  # fmt: skip

    def band_values(self) -> np.ndarray:
        """The value of the parameter in each band: the profile at its middle."""
        n = self.n_bands
        return self.profile_at((np.arange(n) + 0.5) / n)

    def band_models(self) -> tuple[Model, ...]:
        """The model of each band: the model at the value of its band."""
        return self._models

    def band_shares(self, domain: Domain | None = None) -> np.ndarray:
        """The shares of the domain of the bands: equal slabs, or rings of the section
        (exactly, the corners in the last one; without a domain, the rings of the disc of
        the radius)."""
        n = self.n_bands
        if not self.radial:
            return np.full(n, 1.0 / n)
        if domain is None:
            return np.diff((np.arange(n + 1) / n) ** 2)
        u, v = plane_axes(self.axis)
        a, b = 0.5 * float(domain.lengths[u]), 0.5 * float(domain.lengths[v])
        radius = min(a, b) if self.radius is None else float(self.radius)
        return _ring_shares(radius * np.arange(n + 1) / n, a, b)

    # -- properties that depend on the model -----------------------------------------------

    @property
    def supports_periodic(self) -> bool:
        return self.model.supports_periodic

    @property
    def has_level_set(self) -> bool:
        return all(m.has_level_set for m in self.band_models())

    @property
    def count_label(self) -> str:
        return self.model.count_label

    def active_phases(self) -> dict[int, str]:
        out: dict[int, str] = {}
        for m in self.band_models():
            for k, name in m.active_phases().items():
                out.setdefault(k, name)
        return dict(sorted(out.items()))

    # -- realizations ------------------------------------------------------------------------

    def generate(self, domain: Domain, seed: SeedLike = None) -> GradedStructure:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        n = self.n_bands
        seeds = _band_seeds(rng, seed_info, n, self.seeds == "shared")
        bands = [m.generate(domain, s) for m, s in zip(self.band_models(), seeds, strict=True)]
        return GradedStructure(domain, bands, self.axis, self.radial, self.radius,
                               self.parameter, self.band_values(), model=self,
                               seed=seed_info)  # fmt: skip

    def expected_count(self, domain: Domain) -> float | None:
        """The objects of the bands within their bands: the sum of their shares of the
        domain times the counts of their models."""
        total = 0.0
        for share, m in zip(self.band_shares(domain), self.band_models(), strict=True):
            count = m.expected_count(domain)
            if count is None:
                return None
            total += float(share) * float(count)
        return total

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """The number of bands and, when the models of the bands know it, the expected
        volume fraction: the sum of their shares of the domain times theirs."""
        out = {"bands": float(self.n_bands)}
        fractions = [_expected_volume_fraction(m, domain) for m in self.band_models()]
        if all(f is not None for f in fractions):
            shares = self.band_shares(domain)
            out["volume_fraction"] = float(np.dot(shares, np.asarray(fractions, dtype=float)))
        return out

    def bending_gain(self, exponent: float = 2.5) -> float:
        """The flexural rigidity of the rings of a radial gradient over that of a uniform
        section of the same radius and mass (:func:`flexural_rigidity_ratio`), each ring at
        the expected volume fraction of its model, its modulus going as it to the power
        ``exponent``."""
        if not self.radial:
            raise ValueError("bending_gain: a radial gradient (rings)")
        fractions = [_expected_volume_fraction(m, None) for m in self.band_models()]
        if any(f is None for f in fractions):
            raise ValueError("bending_gain: the volume fractions of the bands are not known")
        return flexural_rigidity_ratio(np.asarray(fractions, dtype=float), exponent)
