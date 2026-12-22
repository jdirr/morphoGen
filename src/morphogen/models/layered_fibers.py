"""Layered fibres: the stochastic model of non-woven gas-diffusion layers of Thiedmann,
Fleischer, Hartnig, Lehnert & Schmidt (2008) and Gaiselmann, Thiedmann, Manke, Lehnert &
Schmidt (2012).

The material is a stack of independent layers, each one fibre diameter ``2r`` thick, the
fibres of a layer horizontal and free to interpenetrate: a Boolean model in the plane of
the layer whose germs (a Poisson process of ``intensity`` per unit area) start the courses
of the fibres, planar polygonal tracks of length ``length`` dilated by the ball of radius
``r`` (the eq. 8 of Gaiselmann et al. 2012). The courses are straight, in a direction
uniform in the plane (the layers of straight fibres of Thiedmann et al. 2008, 2009), or
curved: an alternating sequence of straight, left-curved and right-curved parts governed
by three autoregressive processes (:mod:`morphogen.kernels.layered_fibres`), fitted by
Gaiselmann et al. (2012) to the fibres seen on top of a non-woven gas-diffusion layer of
carbon fibres (their segments in µm, :data:`GAISELMANN_2012`).

Closed forms (straight fibres, exact; curved ones, up to the overlaps of a fibre with
itself): the section of a layer at the height ``d`` from its middle plane is a planar
Boolean model of the fibres dilated by the disc of radius ``rho = (r^2 - d^2)^(1/2)``, of
mean area ``2 rho l + pi rho^2``, whose area fraction ``1 - exp(-lambda (2 rho l + pi
rho^2))`` averaged across the layer gives the fibre fraction of the stack
(:func:`slab_fraction`). Gaiselmann et al. take the volume fraction ``pi/4`` times that of
the middle plane (their eqs. 9-12): ``lambda = -log(1 - 1/pi) / (2 r l)``, their 8.067e-7
per µm², stands for a fibre fraction of 0.25 (the slab average: 0.257), not the 0.235 they
state. Non-periodic domains are sampled by plus sampling (germs in the box dilated by the
length of the fibres, the paper's sec. 4.3); in a periodic box the courses wrap around its
faces, and its thickness must be a whole number of layers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from morphogen._utils import check_fraction, check_positive, exactly_one
from morphogen.domain import Domain
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments
from morphogen.seeding import SeedLike, make_rng

#: Courses of the fibres
COURSES = ("curved", "straight")


@dataclass(frozen=True)
class CourseParameters:
    """The parameters of the courses of curved fibres: three bivariate autoregressive
    processes of order two (transitions between the parts, curved parts, straight parts),
    ``Y_i = mu + A1 Y_(i-1) + A2 Y_(i-2) + e_i``, ``e_i`` normal of covariance ``sigma``,
    the first component of each an angle (radians), the second the number of segments of
    a part (transitions) or the length of a segment (parts), in the length unit of the
    fit; ``q`` the order (a part has at least ``q + 1`` segments) and ``radius`` the radius
    of the fibres of the fit, in the same unit."""

    name: str
    mu: tuple
    a1: tuple
    a2: tuple
    sigma: tuple
    q: int = 2
    radius: float = 1.0
    source: str = ""

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``mu`` (3 x 2), ``A1``, ``A2`` and ``sigma`` (3 x 2 x 2)."""
        return (np.array(self.mu, dtype=float), np.array(self.a1, dtype=float),
                np.array(self.a2, dtype=float), np.array(self.sigma, dtype=float))  # fmt: skip

    def means(self) -> np.ndarray:
        """The stationary means ``(I - A1 - A2)^-1 mu`` of the three processes (3 x 2)."""
        mu, a1, a2, _ = self.matrices()
        return np.array([np.linalg.solve(np.eye(2) - a1[k] - a2[k], mu[k]) for k in range(3)])

    def stationary_covariances(self) -> np.ndarray:
        """The stationary covariances (3 x 4 x 4) of ``(Y_t, Y_(t-1))``: the solutions of
        ``G = F G F^T + Q``, ``F = [[A1, A2], [I, 0]]`` the companion matrix and ``Q`` the
        covariance of the residuals in its first block."""
        from scipy.linalg import solve_discrete_lyapunov

        _, a1, a2, sigma = self.matrices()
        out = np.empty((3, 4, 4))
        for k in range(3):
            f = np.zeros((4, 4))
            f[:2, :2], f[:2, 2:], f[2:, :2] = a1[k], a2[k], np.eye(2)
            q = np.zeros((4, 4))
            q[:2, :2] = sigma[k]
            g = solve_discrete_lyapunov(f, q)
            out[k] = 0.5 * (g + g.T)
        return out

    def spectral_radii(self) -> np.ndarray:
        """The spectral radii of the companion matrices: below 1 for stationary
        processes."""
        _, a1, a2, _ = self.matrices()
        out = []
        for k in range(3):
            f = np.zeros((4, 4))
            f[:2, :2], f[:2, 2:], f[2:, :2] = a1[k], a2[k], np.eye(2)
            out.append(float(np.max(np.abs(np.linalg.eigvals(f)))))
        return np.array(out)

    def kernel_arrays(self) -> tuple:
        """The arrays of :mod:`morphogen.kernels.layered_fibres`: ``mu``, ``A1``, ``A2``,
        the Cholesky factors of ``sigma``, the stationary means of ``(Y_t, Y_(t-1))`` and
        the Cholesky factors of their covariances."""
        mu, a1, a2, sigma = self.matrices()
        chol_eps = np.array([np.linalg.cholesky(s) for s in sigma])
        eta = self.means()
        mean4 = np.hstack([eta, eta])
        chol_state = np.array([np.linalg.cholesky(g) for g in self.stationary_covariances()])
        return mu, a1, a2, chol_eps, mean4, chol_state


#: The fit of Gaiselmann et al. (2012, sec. 3.2.2) to the fibres seen on top of a
#: non-woven gas-diffusion layer of carbon fibres of radius 4.75 µm: lengths in µm, the
#: intercepts ``mu`` as printed (the stationary means they give, (-0.01, 2.51), (0.26,
#: 51.94) and (0.0003, 76.84), are ``(I - A1 - A2)^-1 mu`` to their rounding)
GAISELMANN_2012 = CourseParameters(
    name="gaiselmann2012",
    mu=((-0.032, 2.14), (0.334, 36.55), (0.005, 64.38)),
    a1=(((-0.105, 0.001), (-0.005, 0.042)),
        ((0.126, -0.001), (-2.346, 0.193)),
        ((-0.19, -0.00002), (10.346, 0.098))),
    a2=(((-0.278, -0.0004), (0.121, 0.105)),
        ((-0.067, -0.0003), (6.78, 0.081)),
        ((-0.137, -0.00004), (-1.568, 0.064))),
    sigma=(((0.325, -0.039), (-0.039, 2.251)),
           ((0.018, -0.658), (-0.658, 494.5)),
           ((0.01, -0.03), (-0.03, 1185.0))),
    q=2,
    radius=4.75,
    source="Gaiselmann, Thiedmann, Manke, Lehnert & Schmidt (2012), Comput. Mater. Sci. 59, "
    "75-86, sec. 3.2.2",
)  # fmt: skip

#: The named parameters of the curved courses
COURSE_PARAMETERS = {GAISELMANN_2012.name: GAISELMANN_2012}


def course_parameters(name: str) -> CourseParameters:
    """The parameters of curved courses of that name (:data:`COURSE_PARAMETERS`)."""
    try:
        return COURSE_PARAMETERS[name]
    except KeyError:
        raise ValueError(
            f"course_parameters: one of {', '.join(sorted(COURSE_PARAMETERS))}, got {name!r}"
        ) from None


# -- closed forms ---------------------------------------------------------------------------

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(64)
_T = 0.5 * math.pi * _NODES  # angles across the layer: d = r sin t, rho = r cos t
_W = 0.5 * math.pi * _WEIGHTS


def section_area(rho, length: float) -> np.ndarray:
    """Area of a straight fibre of length ``length`` dilated by the disc of radius
    ``rho``: ``2 rho l + pi rho^2``."""
    rho = np.asarray(rho, dtype=float)
    return 2.0 * rho * length + math.pi * rho * rho


def slab_fraction(intensity: float, radius: float, length: float) -> float:
    """Fibre fraction of a layer of straight fibres (spherocylinders of radius ``r`` and
    axis length ``l`` in the middle plane, germs of ``intensity`` per unit area): the
    area fraction ``1 - exp(-lambda (2 rho l + pi rho^2))`` of its sections at the height
    ``d = r sin t`` (``rho = r cos t``) averaged across its thickness,
    ``1/2 int (1 - exp(...)) cos t dt`` over ``t`` in ``(-pi/2, pi/2)``."""
    rho = radius * np.cos(_T)
    covered = -np.expm1(-intensity * section_area(rho, length))
    return float(0.5 * np.sum(_W * covered * np.cos(_T)))


def midplane_fraction(intensity: float, radius: float, length: float) -> float:
    """Area fraction of the middle plane of a layer, ``1 - exp(-lambda (2 r l + pi
    r^2))`` (the ``zeta`` of Gaiselmann et al. 2012, eq. 11)."""
    return float(-math.expm1(-intensity * float(section_area(radius, length))))


def specific_surface(intensity: float, radius: float, length: float) -> float:
    """Surface of the fibres per unit volume of the stack (long fibres: the caps left
    out). The cylinder of a fibre has ``2 r / rho`` of surface per unit length and unit
    height at the height ``d``, a point of it on the boundary of the union when no other
    fibre covers it: ``S_V = lambda l int exp(-lambda (2 rho l + pi rho^2)) dt``."""
    rho = radius * np.cos(_T)
    bare = np.exp(-intensity * section_area(rho, length))
    return float(intensity * length * np.sum(_W * bare))


def intensity_from_fraction(fraction: float, radius: float, length: float) -> float:
    """The intensity of the germs per unit area of a layer that gives the fibre fraction
    ``fraction`` of the stack (:func:`slab_fraction`, solved for the intensity)."""
    from scipy.optimize import brentq

    check_fraction(fraction, "volume_fraction")
    area = float(section_area(radius, length))
    hi = 1.0 / area
    while slab_fraction(hi, radius, length) < fraction:
        hi *= 2.0
    return float(brentq(lambda lam: slab_fraction(lam, radius, length) - fraction, 0.0, hi,
                        xtol=1e-16 * hi, rtol=1e-12))  # fmt: skip


def gaiselmann_intensity(fraction: float, radius: float, length: float) -> float:
    """The intensity of Gaiselmann et al. (2012, eqs. 10-12): ``-log(1 - 4 p / pi) / (2 r
    l)``, the volume fraction taken as ``pi/4`` times the area fraction ``1 - exp(-lambda 2
    r l)`` of the middle plane."""
    return -math.log1p(-4.0 * fraction / math.pi) / (2.0 * radius * length)


# -- single courses -------------------------------------------------------------------------


@dataclass(frozen=True)
class Courses:
    """The whole courses of fibres, started at the origin along the x axis: ``vertices``
    (V x 2), the first vertex of each fibre (``fibres``, one more than the fibres), and
    their parts: kind (-1 right-curved, 0 straight, 1 left-curved), number of segments,
    first segment (counted along all the fibres), and the first part of each fibre
    (``part_fibres``)."""

    vertices: np.ndarray
    fibres: np.ndarray
    kinds: np.ndarray
    sizes: np.ndarray
    firsts: np.ndarray
    part_fibres: np.ndarray

    def __len__(self) -> int:
        return len(self.fibres) - 1

    def polyline(self, f: int) -> np.ndarray:
        """The vertices of the fibre ``f``."""
        return self.vertices[self.fibres[f] : self.fibres[f + 1]]

    def part_polylines(self, kind: int | None = None) -> list[np.ndarray]:
        """The vertices of the parts (of one kind), whole parts only (not cut by the end
        of their fibre)."""
        out = []
        seg_start = np.zeros(len(self), dtype=np.int64)  # first segment of each fibre
        seg_start[1:] = np.cumsum(np.diff(self.fibres) - 1)[:-1]
        for f in range(len(self)):
            verts = self.polyline(f)
            for p in range(self.part_fibres[f], self.part_fibres[f + 1]):
                if kind is not None and self.kinds[p] != kind:
                    continue
                first = self.firsts[p] - seg_start[f]
                last = first + self.sizes[p]
                if last <= len(verts) - 1:
                    out.append(verts[first : last + 1])
        return out

    def kind_fractions(self) -> dict[str, float]:
        """Fractions of the parts that are right-curved, straight and left-curved."""
        n = max(len(self.kinds), 1)
        return {name: float(np.sum(self.kinds == k)) / n
                for name, k in (("right", -1), ("straight", 0), ("left", 1))}  # fmt: skip

    def segment_lengths(self) -> np.ndarray:
        """Lengths of all the segments."""
        out = []
        for f in range(len(self)):
            out.append(np.linalg.norm(np.diff(self.polyline(f), axis=0), axis=1))
        return np.concatenate(out) if out else np.zeros(0)


def fibre_courses(n: int, length: float, *, parameters: str | CourseParameters = "gaiselmann2012",
                  scale: float = 1.0, seed: SeedLike = None) -> Courses:  # fmt: skip
    """The whole courses of ``n`` curved fibres of length ``length``, their segments
    ``scale`` times those of the fit (:class:`Courses`)."""
    from morphogen.kernels.layered_fibres import whole_courses

    params = course_parameters(parameters) if isinstance(parameters, str) else parameters
    rng, _ = make_rng(seed)
    mu, a1, a2, chol_eps, mean4, chol_state = params.kernel_arrays()
    verts, vptr, kinds, sizes, firsts, pptr = whole_courses(
        int(n), float(length), float(scale), int(params.q), mu, a1, a2, chol_eps, mean4,
        chol_state, int(rng.integers(2**31 - 1)))  # fmt: skip
    return Courses(verts, vptr, kinds, sizes, firsts, pptr)


def curvature(polyline) -> float:
    """The curvature measure of Gaiselmann et al. (2012, fig. 12): the area enclosed by a
    track and the chord joining its ends (the shoelace formula of the polygon they close,
    in absolute value), over the square length of the chord (``nan`` for a closed
    track)."""
    p = np.asarray(polyline, dtype=float)
    chord = float(np.linalg.norm(p[-1] - p[0]))
    if chord == 0.0:
        return math.nan
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area / chord**2


# -- the model ------------------------------------------------------------------------------


def _frame(axis: int) -> tuple[int, int, int]:
    """The axes of the plane of the layers (in cyclic order) and the axis of the stack."""
    return (axis + 1) % 3, (axis + 2) % 3, axis


def _clip_segments(seg, lo, hi):
    """The segments ``(x0, y0, x1, y1)`` clipped to the rectangle ``[lo, hi]`` (those
    missing it left out; Liang-Barsky)."""
    a, b = seg[:, :2], seg[:, 2:]
    d = b - a
    t0 = np.zeros(len(seg))
    t1 = np.ones(len(seg))
    keep = np.ones(len(seg), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(2):
            parallel = d[:, k] == 0.0
            keep &= ~(parallel & ((a[:, k] < lo[k]) | (a[:, k] > hi[k])))
            ta = (lo[k] - a[:, k]) / d[:, k]
            tb = (hi[k] - a[:, k]) / d[:, k]
            near = np.where(parallel, -np.inf, np.minimum(ta, tb))
            far = np.where(parallel, np.inf, np.maximum(ta, tb))
            t0 = np.maximum(t0, near)
            t1 = np.minimum(t1, far)
    keep &= t0 <= t1
    out = np.hstack([a + t0[:, None] * d, a + t1[:, None] * d])
    return out[keep]


def _periodic_pieces(seg, lo, size):
    """The segments cut into pieces of at most half the smallest period, each moved by
    whole periods so that its middle lies in the box."""
    longest = 0.5 * float(np.min(size))
    lengths = np.linalg.norm(seg[:, 2:] - seg[:, :2], axis=1)
    pieces = np.maximum(np.ceil(lengths / longest), 1).astype(np.int64)
    if np.any(pieces > 1):
        idx = np.repeat(np.arange(len(seg)), pieces)
        first = np.repeat(np.cumsum(pieces) - pieces, pieces)
        k = (np.arange(len(idx)) - first).astype(float)
        frac0 = k / pieces[idx]
        frac1 = (k + 1.0) / pieces[idx]
        a, d = seg[idx, :2], seg[idx, 2:] - seg[idx, :2]
        seg = np.hstack([a + frac0[:, None] * d, a + frac1[:, None] * d])
    middle = 0.5 * (seg[:, :2] + seg[:, 2:])
    shift = np.floor((middle - lo) / size) * size
    return seg - np.hstack([shift, shift])


@register
@dataclass(frozen=True)
class LayeredFibers(Model):
    """Layers of fibres: a stack of independent layers one fibre diameter ``2r`` thick,
    each a Boolean model of horizontal fibres whose courses start at Poisson germs of the
    plane of the layer, straight or curved (Thiedmann et al. 2008, 2009; Gaiselmann et al.
    2012), dilated by the ball of radius ``r`` (the model of non-woven gas-diffusion layers
    of carbon fibres, of strongly curved fibres in thin layers).

    ``course``: ``curved``, the courses of Gaiselmann et al. (2012), straight, left-curved
    and right-curved parts governed by three autoregressive processes (``course_parameters``,
    their segments ``course_scale`` times those of the fit: by default the radius over the
    4.75 µm of the fit, so that a radius of 4.75 in µm gives the published model); or
    ``straight``. The first direction of a fibre is uniform in its layer, or concentrated
    about the first axis of the layers (``alignment``, the concentration of an axial von
    Mises law). Give the ``intensity`` of the germs per unit area of a layer (Gaiselmann
    et al.: 8.067e-7 per µm² for r = 4.75 µm and fibres of 50 mm) or the fibre fraction of
    the stack (the intensity from the closed form of straight fibres, :func:`slab_fraction`).

    Non-periodic domains are sampled by plus sampling (germs in the box dilated by the
    length of the fibres: tens of thousands of courses for fibres of centimetres, a few
    seconds); in a periodic box the courses wrap around the faces of the layers, whose
    thickness must then be a whole number of diameters.
    """

    name = "layered_fibers"
    family = "Fibres and layers"
    phases: ClassVar[dict[int, str]] = {0: "pores", 1: "fibres"}
    count_label = "fibres"

    radius: float = param(4.75, doc="Fibre radius r: the layers are a diameter 2r thick",
                          unit="length")  # fmt: skip
    length: float = param(50_000.0, doc="Length of the fibres (of their courses)", unit="length")
    intensity: float | None = param(
        None, doc="Germs (starts of the fibres) per unit area of a layer", unit="1/length^2"
    )
    volume_fraction: float | None = param(
        None,
        doc="Fibre fraction of the stack (the intensity from the closed form of straight fibres)",
        kind="fraction",
    )
    course: str = param("curved", doc="Courses of the fibres: curved or straight", kind="str")
    course_parameters: str = param(
        "gaiselmann2012",
        doc="Parameters of the curved courses (gaiselmann2012: fitted to a non-woven "
        "gas-diffusion layer of carbon fibres, lengths in µm)",
        kind="str",
    )
    course_scale: float | None = param(
        None,
        doc="Factor of the lengths of the segments of the curved courses (default: the "
        "radius over that of the fit, 4.75 µm)",
    )
    alignment: float = param(
        0.0,
        doc="Concentration of the first directions of the fibres about the first axis of "
        "the layers (axial von Mises law; 0: uniform)",
    )
    axis: int = param(2, doc="Axis normal to the layers (0, 1 or 2)", kind="int")

    def _validate(self) -> None:
        check_positive(self.radius, "radius")
        check_positive(self.length, "length")
        exactly_one("volume_fraction", self.volume_fraction, "intensity", self.intensity)
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        else:
            check_positive(self.intensity, "intensity")
        if self.course not in COURSES:
            raise ValueError(f"course: one of {', '.join(COURSES)}, got {self.course!r}")
        course_parameters(self.course_parameters)
        if self.course_scale is not None:
            check_positive(self.course_scale, "course_scale")
        check_positive(self.alignment, "alignment", allow_zero=True)
        if self.axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")

    # -- parameters -----------------------------------------------------------------------

    @property
    def lam(self) -> float:
        """Germs per unit area of a layer."""
        if self.intensity is not None:
            return float(self.intensity)
        return intensity_from_fraction(self.volume_fraction, self.radius, self.length)

    @property
    def parameters_of_courses(self) -> CourseParameters:
        return course_parameters(self.course_parameters)

    @property
    def scale(self) -> float:
        """Factor of the lengths of the segments of the curved courses."""
        if self.course_scale is not None:
            return float(self.course_scale)
        return self.radius / self.parameters_of_courses.radius

    def directions(self, rng, n: int) -> np.ndarray:
        """First directions (angles from the first axis of the layers) of ``n`` fibres:
        uniform, or of the axial von Mises law of concentration ``alignment``."""
        if self.alignment == 0.0:
            return rng.uniform(0.0, 2.0 * math.pi, n)
        half = 0.5 * rng.vonmises(0.0, self.alignment, n)
        return half + math.pi * rng.integers(0, 2, n)

    def layers(self, domain: Domain) -> int:
        """Number of layers in the domain (the last one cut by its top face, unless the
        box is periodic)."""
        thickness = float(domain.size[self.axis]) / (2.0 * self.radius)
        if domain.periodic:
            return max(round(thickness), 1)
        return max(math.ceil(thickness - 1e-9), 1)

    # -- generation -----------------------------------------------------------------------

    def courses(self, rng, starts, directions, lo, hi, reach, keep_all) -> np.ndarray:
        """Segments ``(x0, y0, x1, y1)`` of the courses of the fibres started at
        ``starts`` (n x 2) in the ``directions``: all of them (``keep_all``) or those
        meeting the rectangle ``[lo, hi]`` dilated by ``reach``."""
        n = len(starts)
        if self.course == "straight":
            ends = starts + self.length * np.column_stack([np.cos(directions),
                                                           np.sin(directions)])  # fmt: skip
            seg = np.hstack([starts, ends]) if n else np.zeros((0, 4))
            return seg if keep_all else _clip_segments(seg, lo - reach, hi + reach)
        from morphogen.kernels.layered_fibres import clipped_courses

        params = self.parameters_of_courses
        mu, a1, a2, chol_eps, mean4, chol_state = params.kernel_arrays()
        seg, _ = clipped_courses(
            np.ascontiguousarray(starts, dtype=float), np.ascontiguousarray(directions),
            float(self.length), self.scale, int(params.q), mu, a1, a2, chol_eps, mean4,
            chol_state, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float),
            float(reach), bool(keep_all), int(rng.integers(2**31 - 1)))  # fmt: skip
        return seg

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        self._check_domain(domain)
        rng, seed_info = make_rng(seed)
        u, v, w = _frame(self.axis)
        r = self.radius
        if domain.periodic:
            thickness = float(domain.size[w]) / (2.0 * r)
            if abs(thickness - round(thickness)) > 1e-6 * max(thickness, 1.0) or thickness < 0.5:
                raise ValueError(
                    f"layered_fibers: in a periodic box the thickness ({domain.size[w]:g}) must "
                    f"be a whole number of fibre diameters ({2.0 * r:g})"
                )
        lo = np.array([domain.lower[u], domain.lower[v]])
        hi = np.array([domain.upper[u], domain.upper[v]])
        reach = 0.0 if domain.periodic else self.length + r
        window_lo, window_size = lo - reach, (hi - lo) + 2.0 * reach
        lam = self.lam
        n_layers = self.layers(domain)
        pieces, germs = [], 0
        for k in range(n_layers):
            n = int(rng.poisson(lam * float(np.prod(window_size))))
            germs += n
            starts = window_lo + rng.random((n, 2)) * window_size
            seg = self.courses(rng, starts, self.directions(rng, n), lo, hi, r, domain.periodic)
            if domain.periodic and len(seg):
                seg = _periodic_pieces(seg, lo, hi - lo)
            height = float(domain.lower[w]) + (2 * k + 1) * r
            a = np.empty((len(seg), 3))
            b = np.empty((len(seg), 3))
            a[:, u], a[:, v], a[:, w] = seg[:, 0], seg[:, 1], height
            b[:, u], b[:, v], b[:, w] = seg[:, 2], seg[:, 3], height
            pieces.append((a, b))
        start = np.vstack([p[0] for p in pieces]) if pieces else np.zeros((0, 3))
        end = np.vstack([p[1] for p in pieces]) if pieces else np.zeros((0, 3))
        segments = Segments(start, end, np.full(len(start), r), round_caps=True)
        micro = PrimitiveUnion(domain, segments=segments, model=self, seed=seed_info)
        micro.metadata["summary"] = {"layers": n_layers, "germs": germs,
                                     "segments": len(start)}  # fmt: skip
        return micro

    # -- theory ---------------------------------------------------------------------------

    def expected_count(self, domain: Domain) -> float:
        """Mean number of germs (starts of fibres) in the layers of the domain."""
        u, v, _ = _frame(self.axis)
        return self.lam * float(domain.size[u] * domain.size[v]) * self.layers(domain)

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        """Closed forms of straight fibres (curved ones: above by the overlaps of a fibre
        with itself): the fibre fraction of the stack and of the middle planes of the
        layers, the fibre length per unit area of a layer and per unit volume, and the
        specific surface of long fibres."""
        lam, r, length = self.lam, self.radius, self.length
        return {
            "intensity": lam,
            "volume_fraction": slab_fraction(lam, r, length),
            "midplane_fraction": midplane_fraction(lam, r, length),
            "length_density_layer": lam * length,
            "length_density": lam * length / (2.0 * r),
            "specific_surface": specific_surface(lam, r, length),
        }
