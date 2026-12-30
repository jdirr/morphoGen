"""Notched fatigue tests against the critical distances of
:mod:`morphogen.homogenization.critical_distance`: the notched specimens of the benchmark of
COST CA23109 (:mod:`morphogen.validation.multiaxial_fatigue`) in five materials, their
elastic fields solved here, the lengths of the theory found from some of their series and
the lives of the others predicted.

**The specimens** (:data:`SPECIMENS`): bars and plates whose dimensions the record does not
give, read from the drawings of the papers (mm): the outer diameter ``D``, the net diameter
at the root ``d``, the opening angle ``2α`` and the root radius ``ρ`` as measured where the
papers measured it; a plate is read in its plane in the same terms (:class:`NotchedBar`).

* 42CrMo4+QT, Santus et al. (2018): ``D = 20``, ``d = 14``, ``2α = 90°``, ``ρ = 0.21``
  (nominal 0.2), axial (their Fig. 4); their blunt notch (``ρ = 1``) is not in the record.
* 42CrMo4+QT, Benedetti et al. (2022): axial ``D = 20``, ``d = 14``, ``2α = 60°``,
  ``ρ = 0.120``; torsional ``D = 30``, ``d = 22.5``, ``2α = 60°``, ``ρ = 0.157`` (nominal
  0.1; their Fig. 10 and text).
* EN-GJS-600-3, Pedranz et al. (2023), ``d = 14``, ``2α = 60°`` unless said (their
  Fig. 3 and Table 2): sharp axial ``D = 20``, ``ρ = 0.30`` (c, fully reversed); sharp
  axial ``2α = 90°``, ``ρ = 0.22`` (i, at ``R = 0.1``: the record keeps both in one
  family, told apart by their ratio as the paper's tables are); sharp torsional
  ``D = 18.6``, ``ρ = 0.23`` (d); sharp multiaxial ``D = 20``, ``ρ = 0.23`` (e); blunt
  axial, torsional and multiaxial, ``ρ = 1``, ``D = 20``, 18.6 and 20 (f, g, h).
* Ti-6Al-4V, Meneghetti et al. (2018, Fig. 3, Table 3): sharp ``2α = 90°``, ``ρ = 0.1``,
  ``D = 25``, ``d = 13`` (tension, torsion) and ``D = 24``, ``d = 12`` (bending, torsion,
  both); blunt, a U-notch of ``ρ = 4``, ``D = 24``, ``d = 12``.
* En3B, Susmel & Taylor (2008, Fig. 8, Tables 1-3): ``D = 8``, ``d = 5``, ``2α = 60°``,
  ``ρ = 0.2`` (the record's "r03" and "TSN"), 1.25, and 4 (a groove: its arc meets the
  outer surface); (2007, Fig. 5): plates 25 mm wide and 6 thick, an edge V-notch 4 deep
  (``2α = 60°``, ``ρ = 0.12``), an edge U-notch 5 deep (``ρ = 1.5``), central holes of 8
  and 3.5 mm.
* AISI 316L wrought, Braun et al. (2024, Fig. 2): plates 14 mm wide and 4 thick, an edge
  notch 4 deep (V: ``2α = 135°``, ``ρ = 0.05``; U: ``ρ = 2``) and across it a cutout of
  radius 30, 4 deep. Their paper's stress concentration factors (5.75, 1.87) are those of
  the same notches on both edges of the plate (``symmetric_axis``: 5.77, 1.87); the plates
  tested, read with their ends free to turn, give 5.01 and 1.65.

The stresses of the record are nominal: over the net section of round bars (``σ_n = 4 F
/ (π d²)``, ``32 M / (π d³)`` in bending, ``τ_n = 16 T / (π d³)``) and of Braun et al.'s
plates, over the gross width of Susmel & Taylor's (as their paper gives them). The elastic
constants are those of each publication, or of the record's summaries (:data:`ELASTIC`).

**The fields** (:func:`notch_field`). A round bar under tension and under torsion is each a
problem of the half meridian section ``z >= 0`` (the plane of the notch a plane of
symmetry: ``u_z = 0`` in tension, ``u_θ = 0`` in torsion), the far end loaded by the
stresses of the unnotched bar ``2 D`` away (uniform, or linear in the radius), the radial
and the circumferential displacements zero on the axis. The displacements ``(u_r, u_z)``
(tension: strains ``ε_rr, ε_zz, ε_θθ = u_r / r, γ_rz``) or ``u_θ`` (torsion: ``γ_rθ =
∂u_θ/∂r - u_θ / r``, ``γ_zθ``) are interpolated on 9-node quadrilaterals, integrated by
Gauss' rule of 3 x 3 points weighted by ``2 π r``. Bending is the first harmonic of the
meridian (``u_r = U cos θ``, ``u_z = W cos θ``, ``u_θ = V sin θ``; ``W = 0`` and ``U + V =
0`` on the axis); a plate is read in its plane in plane stress, its ends loaded by a uniform
stress or held in a grip that does not turn, a central hole as the quarter of the plate, a
plate notched on both edges as its half. The mesh (:func:`meridian_mesh`) is a transfinite
interpolation of four edges: the surface from
the root (its arc, the flank and the outer surface), its nodes from a fortieth of the root
radius apart, the steps growing by 12 %; the plane of the notch, graded towards the root
alike; the other edge (the axis, a plate's edge or a cutout) and the far end (a node of the
surface moved onto each of its turns). Its rows are straight, at the heights of the nodes of
the surface for V-notches, so that the elements at the root are squares of the first step,
and slanted along flanks that run across the bar. The stresses at the root, in the frame
``x`` radial, ``y`` hoop, ``z`` axial, are those of the Cartesian frame of the bisector.
Along the bisector they are read in the elements of the first row; the mean over the ball
of radius ``R`` about the root of a round bar is the integral over the meridian (8 x 8
Gauss points per element near the root) of the stresses turned about the axis over the arc
of each circle within the ball, ``|θ| <= arccos((r² + r_0² + z² - R²) / (2 r r_0))``.

**The lengths** (:func:`lengths_from_plain`, :func:`lengths_from_notches`). At each life of
a grid spanning the tests of both series (or the lives that published curves span), the
median S–N curves (fitted with their run-outs,
:func:`~morphogen.homogenization.sn_curves.fit_sn`, or the paper's where the record lacks
the series: :data:`PUBLISHED`) give the plain and the notched nominal strengths, or those of
two notches: the inverse search finds the length at which the method reads the plain
strength from the notch (the opening stress ``σ_zz`` in tension, bending and plates, the
shear ``τ_θz`` in torsion), or the length and the strength at which the two notches read
one (:func:`~morphogen.homogenization.critical_distance.two_notches`); between the lives of
the grid the lengths are interpolated in ``log``, beyond them held.

**The lives** (:func:`notched_life_ratios`). Each criterion in finite life
(:class:`~morphogen.homogenization.fatigue.FiniteLife`) is calibrated on the plain curves of
tension and torsion, or on the strengths that two notches give; the history of the stress
tensor that the method reads is ``σ_n(t) A + τ_n(t) T``, ``A`` and ``T`` the tensors read
in the fields of a unit nominal tension (or bending) and torsion of the specimen, and its
life ``N`` that at which the criterion at ``N`` finds the stresses read at the lengths of
``N`` at its limit (the lengths of mode I for both loads, or of each mode for its own load,
``"modes"``), or at the root (``"root"``, the peak of the elastic stress, no length): Brent's
method on ``log N``, the utilization growing with ``N``. Plates tested in tension alone are
judged by the plain curve of their own load ratio (``"uniaxial"``). The tensors read at a
length are interpolated in a table (:func:`reader`) that, along the bisector, stops at the
longest length whose reach the ligament holds.

**Verification** (:func:`santus_lengths`). From the fatigue limits of their Table 2 (at
10⁷ cycles, P50: plain 390 and 337 MPa, blunt 163 and 119, sharp 87.5 and 80.5 at ``R =
-1`` and 0.1), the lengths of the line and point methods of Santus et al.'s Table 3 found
again from the fields solved here.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, sparse
from scipy.sparse import linalg as sparse_linalg

from morphogen.homogenization.critical_distance import (
    REACH,
    CriticalDistance,
    critical_length,
    inverse_length,
    two_notches,
)
from morphogen.homogenization.fatigue import FiniteLife
from morphogen.homogenization.sn_curves import SNCurve, fit_sn

#: The publications of the notched series
SANTUS_2018 = "10.1016/j.ijfatigue.2018.03.037"
BENEDETTI_2022 = "10.1016/j.ijfatigue.2022.106787"
PEDRANZ_2023 = "10.1016/j.ijfatigue.2023.107824"
#: The sources of the dimensions of the specimens
SOURCES = (
    "C. Santus, D. Taylor, M. Benedetti (2018), Experimental determination and sensitivity "
    "analysis of the fatigue critical distance obtained with rounded V-notched specimens, "
    "Int. J. Fatigue 113, 113-125, doi:10.1016/j.ijfatigue.2018.03.037",
    "M. Benedetti, C. Santus, F. Berto (2022), Inverse determination and probability "
    "distribution of the mode III strain energy density control radius, Int. J. Fatigue 159, "
    "106787, doi:10.1016/j.ijfatigue.2022.106787",
    "M. Pedranz, V. Fontanari, C. Santus, D. Lusuardi, F. Berto, M. Benedetti (2023), A strain "
    "energy density design approach for large cast iron components: from microstructural "
    "analysis to multiaxial fatigue response, Int. J. Fatigue 175, 107824, "
    "doi:10.1016/j.ijfatigue.2023.107824",
    "G. Meneghetti, A. Campagnolo, F. Berto, K. Tanaka (2018), Notched Ti-6Al-4V titanium bars "
    "under multiaxial fatigue: synthesis of crack initiation life based on the averaged strain "
    "energy density, Theor. Appl. Fract. Mech. 96, 509-533, doi:10.1016/j.tafmec.2018.06.010",
    "L. Susmel, D. Taylor (2007), A novel formulation of the theory of critical distances to "
    "estimate lifetime of notched components in the medium-cycle fatigue regime, Fatigue "
    "Fract. Eng. Mater. Struct. 30, 567-581, doi:10.1111/j.1460-2695.2007.01122.x",
    "L. Susmel, D. Taylor (2008), The modified Wöhler curve method applied along with the "
    "theory of critical distances to estimate finite life of notched components subjected to "
    "complex multiaxial loading paths, Fatigue Fract. Eng. Mater. Struct. 31, 1047-1064, "
    "doi:10.1111/j.1460-2695.2008.01296.x",
    "M. Braun et al. (2024), Fatigue crack initiation and propagation in plain and notched "
    "PBF-LB/M, WAAM, and wrought 316L stainless steel specimens, Mater. Des. 244, 113122, "
    "doi:10.1016/j.matdes.2024.113122",
)
MENEGHETTI_2018 = "10.1016/j.tafmec.2018.06.010"
SUSMEL_2007 = "10.1111/j.1460-2695.2007.01122.x"
SUSMEL_2008 = "10.1111/j.1460-2695.2008.01296.x"
BRAUN_2024 = "10.1016/j.matdes.2024.113122"
#: Young's modulus (MPa) and Poisson's ratio of the materials of each publication (its
#: own, or the record's summary where it gives none)
ELASTIC = {
    SANTUS_2018: (206000.0, 0.33),
    BENEDETTI_2022: (206000.0, 0.33),
    PEDRANZ_2023: (174000.0, 0.27),
    MENEGHETTI_2018: (110000.0, 0.3),
    SUSMEL_2007: (197400.0, 0.3),
    SUSMEL_2008: (208500.0, 0.3),
    BRAUN_2024: (219000.0, 0.29),
}
#: The criteria judged in finite life (Sines takes a curve of repeated tension, which the
#: calibrations lack)
LIFE_CRITERIA = ("crossland", "dang_van", "findley", "matake")
#: The ways the stress of a test is read: at the root, or at the lengths of mode I for both
#: loads, or of each mode for its own load
READINGS = ("root", "mode I", "modes")


# -- the notched bar --------------------------------------------------------------------------


@dataclass(frozen=True)
class NotchedBar:
    """A notched bar (mm and degrees), round or flat: its ``outer`` diameter ``D``, its
    ``net`` diameter at the root ``d``, the opening ``angle`` of the notch ``2α`` (0 for a
    U-notch) and its root ``radius`` ``ρ``; ``length`` the half-length modelled from the plane
    of the notch (``2 D`` by default). A root radius larger than the arc that the depth
    allows makes a circular groove, the arc meeting the outer surface without a flank.

    A plate is read in its plane in the same terms, ``D / 2`` the distance from its other edge
    (at ``x = 0``) to its notched edge and ``d / 2`` that to the root: an edge notch. A
    ``cutout`` (its radius and depth) cuts the other edge across from the notch; with
    ``symmetric_outer`` the outer edge beyond the notch is a plane of symmetry, as for a
    central hole of radius ``ρ`` (``angle = 0``, depth ``ρ``, ``D / 2`` the half-width of
    the plate, ``x = 0`` its free edge); with ``symmetric_axis`` the other edge is one, the
    plate notched alike on both edges (``D`` its width, ``d`` its net width)."""

    outer: float
    net: float
    angle: float
    radius: float
    length: float | None = None
    cutout: tuple[float, float] | None = None
    symmetric_outer: bool = False
    symmetric_axis: bool = False

    def __post_init__(self) -> None:
        for name in ("outer", "net", "radius"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"NotchedBar: a positive {name}, got {value!r}")
        if not self.net < self.outer:
            raise ValueError("NotchedBar: a net diameter below the outer one")
        if not 0.0 <= float(self.angle) < 180.0:
            raise ValueError("NotchedBar: an opening angle in [0, 180) degrees")
        if self.cutout is not None:
            radius, depth = (float(v) for v in self.cutout)
            if not (0.0 < depth < 0.5 * self.net and depth < radius):
                raise ValueError("NotchedBar: a cutout shallower than its radius and the root")
        if self.symmetric_axis and (self.cutout is not None or self.symmetric_outer):
            raise ValueError(
                "NotchedBar: a plane of symmetry on the other edge, with no cutout "
                "and a free outer edge"
            )
        if self.length is not None and not float(self.length) > max(
            self._mouth()[1], self._cutout_reach()
        ):
            raise ValueError("NotchedBar: a half-length beyond the notch")

    @property
    def depth(self) -> float:
        """The depth of the notch, ``(D - d) / 2``."""
        return 0.5 * (self.outer - self.net)

    @property
    def half_length(self) -> float:
        return 2.0 * self.outer if self.length is None else float(self.length)

    def _reach(self) -> float:
        """The angle of the arc from the root: to the flank, or to the outer surface where
        it meets it first (a groove)."""
        reach = 0.5 * math.pi - math.radians(0.5 * self.angle)
        cosine = 1.0 - self.depth / self.radius  # where the circle meets r = D / 2
        if cosine > -1.0:
            reach = min(reach, math.acos(min(1.0, cosine)))
        return reach

    def _flank_start(self) -> tuple[float, float]:
        """The point where the root arc ends (r, z)."""
        reach = self._reach()
        centre = 0.5 * self.net + self.radius
        return centre - self.radius * math.cos(reach), self.radius * math.sin(reach)

    def _flank(self) -> float:
        """The length of the flank (nought for a groove)."""
        half = math.radians(0.5 * self.angle)
        return max(0.0, (0.5 * self.outer - self._flank_start()[0]) / math.cos(half))

    def _mouth(self) -> tuple[float, float]:
        half = math.radians(0.5 * self.angle)
        start = self._flank_start()
        flank = self._flank()
        return start[0] + flank * math.cos(half), start[1] + flank * math.sin(half)

    def profile(self, s) -> np.ndarray:
        """The points (``n x 2``, ``r`` and ``z``) of the surface at the arc lengths ``s``
        from the root: the arc of the root, the flank, then the outer surface up to the
        end."""
        s = np.asarray(s, dtype=float)
        half = math.radians(0.5 * self.angle)
        centre = 0.5 * self.net + self.radius
        arc = self.radius * self._reach()
        start = np.array(self._flank_start())
        flank = self._flank()
        mouth = np.array(self._mouth())
        out = np.empty((s.size, 2))
        on_arc = s <= arc
        phi = s[on_arc] / self.radius
        out[on_arc] = np.column_stack([centre - self.radius * np.cos(phi),
                                       self.radius * np.sin(phi)])  # fmt: skip
        on_flank = (s > arc) & (s <= arc + flank)
        t = s[on_flank] - arc
        out[on_flank] = start + t[:, None] * np.array([math.cos(half), math.sin(half)])
        beyond = s > arc + flank
        out[beyond] = np.column_stack([np.full(beyond.sum(), 0.5 * self.outer),
                                       mouth[1] + s[beyond] - arc - flank])  # fmt: skip
        return out

    def _cutout_reach(self) -> float:
        """The height up to which the cutout cuts the other edge (0 without one)."""
        if self.cutout is None:
            return 0.0
        radius, depth = (float(v) for v in self.cutout)
        return math.sqrt(radius**2 - (radius - depth) ** 2)

    def left(self, z) -> np.ndarray:
        """The other edge at the heights ``z``: 0 (the axis of a round bar, the straight
        edge of a plate), or the arc of the cutout."""
        z = np.abs(np.asarray(z, dtype=float))
        if self.cutout is None:
            return np.zeros(z.shape)
        radius, depth = (float(v) for v in self.cutout)
        inside = z < self._cutout_reach()
        out = np.zeros(z.shape)
        out[inside] = depth - radius + np.sqrt(radius**2 - z[inside] ** 2)
        return np.maximum(out, 0.0)

    @property
    def corners(self) -> tuple[float, ...]:
        """The arc lengths from the root at which the surface turns (the end of the arc, the
        mouth of the notch), and that at the height where the cutout ends."""
        arc = self.radius * self._reach()
        out = [arc, arc + self._flank()]
        reach = self._cutout_reach()
        if reach > self._mouth()[1]:
            out.append(arc + self._flank() + reach - self._mouth()[1])
        return tuple(sorted(set(out)))

    @property
    def perimeter(self) -> float:
        """The length of the surface from the root to the end of the model."""
        return self.radius * self._reach() + self._flank() + self.half_length - self._mouth()[1]


def _graded(length: float, first: float, growth: float, largest: float) -> np.ndarray:
    """Positions from 0 to ``length``: steps from ``first`` growing by ``growth`` up to
    ``largest``, scaled to end at ``length``."""
    steps, total = [], 0.0
    step = first
    while total + step < length:
        steps.append(step)
        total += step
        step = min(step * growth, largest)
    if steps and length - total < 0.5 * steps[-1]:
        steps[-1] += length - total
    else:
        steps.append(length - total)
    return np.concatenate([[0.0], np.cumsum(steps)]) * (length / sum(steps))


def _with_middles(corners: np.ndarray) -> np.ndarray:
    """The corner positions and the middles between them (2 n + 1)."""
    out = np.empty(2 * corners.size - 1)
    out[0::2] = corners
    out[1::2] = 0.5 * (corners[:-1] + corners[1:])
    return out


@dataclass
class MeridianMesh:
    """A mesh of 9-node quadrilaterals of the half section of a notched bar (``z >= 0``):
    its ``nodes`` (``n x 2``: ``r``, ``z``), its ``elements`` (``m x 9``, the corners
    counterclockwise, the middles of the sides, the centre), and the nodes on the ``axis``
    (the other edge of a plate), on the plane of the notch (``plane``), on the loaded
    ``end`` and on the ``surface`` of the notch."""

    nodes: np.ndarray
    elements: np.ndarray
    axis: np.ndarray
    plane: np.ndarray
    end: np.ndarray
    bar: NotchedBar
    surface: np.ndarray | None = None


def meridian_mesh(bar: NotchedBar, *, first: float | None = None, growth: float = 1.12,
                  columns: int = 48, slant: float | None = None) -> MeridianMesh:  # fmt: skip
    """The mesh of the half section by transfinite interpolation: rows that end at the nodes
    of the surface (steps from ``first``, a fortieth of the root radius by default, growing
    by ``growth`` along the surface from the root; a node on each turn of the surface),
    columns from the other edge graded towards the root in the plane of the notch (the
    largest step a third of ``columns``-th of the net radius), the width a row gains over
    that of the plane of the notch spread evenly over them.

    The rows are straight. Each starts on the other edge at the height of its node of the
    surface raised by ``slant`` times the arc length that the surface has gone beyond its
    height (``(1 - slant) z + slant s``, the raise brought back to nought along the outer
    surface up to the end): 0, rows across the bar, for V-notches; one half by default for
    notches whose flanks run across the bar (an opening angle below 30°), where rows at the
    heights of their nodes would fold."""
    first = bar.radius / 40.0 if first is None else float(first)
    if slant is None:
        slant = 0.5 if bar.angle < 30.0 else 0.0
    net = 0.5 * bar.net
    s = _graded(bar.perimeter, first, growth, largest=0.5 * bar.outer / 8)
    for corner in bar.corners:
        nearest = int(np.argmin(np.abs(s[1:-1] - corner))) + 1
        s[nearest] = corner
    s = _with_middles(np.unique(s))
    surface = bar.profile(s)
    z_right = surface[:, 1]
    # the heights of the rows on the other edge
    raise_ = slant * (s - z_right)
    mouth = bar.corners[1] if len(bar.corners) > 1 else bar.corners[0]
    beyond = s > mouth
    if beyond.any() and slant > 0.0:
        at_mouth = float(np.interp(mouth, s, raise_))
        raise_[beyond] = at_mouth * (s[-1] - s[beyond]) / (s[-1] - mouth)
    z_left = z_right + raise_
    left = bar.left(z_left)[:, None]
    left0 = float(bar.left(0.0))
    depth = _graded(net - left0, first, growth, largest=net / max(columns // 3, 1))
    bottom = _with_middles(net - left0 - depth[::-1])  # from the other edge, graded to the root
    count = bottom.size
    share = np.linspace(0.0, 1.0, count)
    width_top = 0.5 * bar.outer - float(bar.left(bar.half_length))
    top = _with_middles(np.linspace(0.0, width_top, (count - 1) // 2 + 1))
    width = surface[:, :1] - left
    blend = z_right[:, None] / bar.half_length
    r = (
        left
        + (1.0 - blend) * (bottom[None, :] + share[None, :] * (width - (net - left0)))
        + (blend * (top[None, :] + share[None, :] * (width - width_top)))
    )
    across = (r - left) / width
    z = z_left[:, None] + across * (z_right - z_left)[:, None]
    rows = surface.shape[0]
    nodes = np.column_stack([r.ravel(), z.ravel()])
    index = np.arange(rows * count).reshape(rows, count)
    elements = []
    for j in range(0, rows - 1, 2):
        for i in range(0, count - 1, 2):
            elements.append([index[j, i], index[j, i + 2], index[j + 2, i + 2], index[j + 2, i],
                             index[j, i + 1], index[j + 1, i + 2], index[j + 2, i + 1],
                             index[j + 1, i], index[j + 1, i + 1]])  # fmt: skip
    return MeridianMesh(
        nodes=nodes,
        elements=np.asarray(elements, dtype=np.int64),
        axis=index[:, 0].copy(),
        plane=index[0, :].copy(),
        end=index[-1, :].copy(),
        bar=bar,
        surface=index[:, -1].copy(),
    )


# -- the elastic fields ---------------------------------------------------------------------

#: The loads of a notched bar: round bars in tension, torsion and bending, plates in tension
KINDS = ("axial", "torsion", "bending", "plane")


def _shape(xi: np.ndarray, eta: np.ndarray):
    """The 9-node shape functions and their derivatives at points (xi, eta)."""

    def lagrange(t):
        return np.stack([0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0)], axis=-1)

    def slope(t):
        return np.stack([t - 0.5, -2.0 * t, t + 0.5], axis=-1)

    # local node k at (a, b) indices in {0, 1, 2} of xi and eta
    order = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (1, 1)]
    lx, ly, dx, dy = lagrange(xi), lagrange(eta), slope(xi), slope(eta)
    n = np.stack([lx[..., a] * ly[..., b] for a, b in order], axis=-1)
    dn_dxi = np.stack([dx[..., a] * ly[..., b] for a, b in order], axis=-1)
    dn_deta = np.stack([lx[..., a] * dy[..., b] for a, b in order], axis=-1)
    return n, dn_dxi, dn_deta


def _gauss(points: int):
    x, w = np.polynomial.legendre.leggauss(points)
    xi, eta = np.meshgrid(x, x, indexing="ij")
    return xi.ravel(), eta.ravel(), np.outer(w, w).ravel()


def _geometry(mesh: MeridianMesh, xi, eta):
    """Shape functions, their gradients in (r, z), the radius and the Jacobian of each
    element at the points (xi, eta): (m x p x 9), (m x p x 9 x 2), (m x p), (m x p)."""
    n, dxi, deta = _shape(np.asarray(xi), np.asarray(eta))
    coords = mesh.nodes[mesh.elements]  # m x 9 x 2
    # m x p x 2 x 2, the rows the derivatives along xi and eta
    jac = np.stack([np.einsum("pk,mkc->mpc", dxi, coords),
                    np.einsum("pk,mkc->mpc", deta, coords)], axis=-2)  # fmt: skip
    det = jac[..., 0, 0] * jac[..., 1, 1] - jac[..., 0, 1] * jac[..., 1, 0]
    if not np.all(det > 0):
        raise ValueError("meridian mesh: an element folded over itself")
    inv = (
        np.stack(
            [
                np.stack([jac[..., 1, 1], -jac[..., 0, 1]], -1),
                np.stack([-jac[..., 1, 0], jac[..., 0, 0]], -1),
            ],
            -2,
        )
        / det[..., None, None]
    )
    local = np.stack([np.broadcast_to(dxi, (*det.shape, 9)),
                      np.broadcast_to(deta, (*det.shape, 9))], axis=-1)  # fmt: skip
    grad = np.einsum("mpka,mpca->mpkc", local, inv)  # the derivatives along r and z
    radius = np.einsum("pk,mk->mp", n, coords[..., 0])
    return np.broadcast_to(n, (*det.shape, 9)), grad, radius, det


def _lame(young: float, poisson: float) -> tuple[float, float]:
    return (young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
            young / (2.0 * (1.0 + poisson)))  # fmt: skip


#: Degrees of freedom per node of each load
_PER = {"axial": 2, "torsion": 1, "bending": 3, "plane": 2}


def _strains(kind: str, n, grad, radius) -> np.ndarray:
    """The strain-displacement matrices (... x strains x dofs of the element). Tension: the
    strains ``ε_rr, ε_zz, ε_θθ = u_r / r, γ_rz`` of ``(u_r, u_z)``; torsion: the shears
    ``γ_rθ, γ_zθ`` of ``u_θ``; bending, the first harmonic ``u_r = U cos θ, u_z = W cos θ,
    u_θ = V sin θ``: the amplitudes ``ε_rr, ε_zz, ε_θθ = (U + V) / r, γ_rz`` (of ``cos θ``),
    ``γ_rθ = V_r - (U + V) / r, γ_zθ = V_z - W / r`` (of ``sin θ``) of ``(U, W, V)``; a plate
    in its plane: ``ε_xx, ε_zz, γ_xz`` of ``(u_x, u_z)``."""
    shape = n.shape[:-1]
    if kind == "axial":
        b = np.zeros((*shape, 4, 18))
        b[..., 0, 0::2] = grad[..., 0]
        b[..., 1, 1::2] = grad[..., 1]
        b[..., 2, 0::2] = n / radius[..., None]
        b[..., 3, 0::2] = grad[..., 1]
        b[..., 3, 1::2] = grad[..., 0]
        return b
    if kind == "bending":
        b = np.zeros((*shape, 6, 27))
        over = n / radius[..., None]
        b[..., 0, 0::3] = grad[..., 0]
        b[..., 1, 1::3] = grad[..., 1]
        b[..., 2, 0::3] = over
        b[..., 2, 2::3] = over
        b[..., 3, 0::3] = grad[..., 1]
        b[..., 3, 1::3] = grad[..., 0]
        b[..., 4, 0::3] = -over
        b[..., 4, 2::3] = grad[..., 0] - over
        b[..., 5, 1::3] = -over
        b[..., 5, 2::3] = grad[..., 1]
        return b
    if kind == "plane":
        b = np.zeros((*shape, 3, 18))
        b[..., 0, 0::2] = grad[..., 0]
        b[..., 1, 1::2] = grad[..., 1]
        b[..., 2, 0::2] = grad[..., 1]
        b[..., 2, 1::2] = grad[..., 0]
        return b
    b = np.zeros((*shape, 2, 9))
    b[..., 0, :] = grad[..., 0] - n / radius[..., None]
    b[..., 1, :] = grad[..., 1]
    return b


def _elasticity(kind: str, young: float, poisson: float) -> np.ndarray:
    lam, mu = _lame(young, poisson)
    if kind in ("axial", "bending"):
        out = np.zeros((6, 6) if kind == "bending" else (4, 4))
        out[:3, :3] = np.full((3, 3), lam) + 2.0 * mu * np.eye(3)
        out[3, 3] = mu
        if kind == "bending":
            out[4, 4] = out[5, 5] = mu
        return out
    if kind == "plane":  # plane stress
        factor = young / (1.0 - poisson**2)
        return factor * np.array([[1.0, poisson, 0.0], [poisson, 1.0, 0.0],
                                  [0.0, 0.0, 0.5 * (1.0 - poisson)]])  # fmt: skip
    return mu * np.eye(2)


def _end_forces(mesh: MeridianMesh, traction, weight=None) -> np.ndarray:
    """The nodal forces of a traction ``traction(r)`` over the loaded end (per node of the
    end, in its direction), weighted by ``weight(r)`` (``2 π r`` over the circles of a round
    bar by default)."""
    weight = (lambda r: 2.0 * math.pi * r) if weight is None else weight
    nodes = mesh.end
    r_end = mesh.nodes[nodes, 0]
    out = np.zeros(nodes.size)
    x, w = np.polynomial.legendre.leggauss(4)
    shape = np.stack([0.5 * x * (x - 1.0), 1.0 - x * x, 0.5 * x * (x + 1.0)], axis=-1)
    slope = np.stack([x - 0.5, -2.0 * x, x + 0.5], axis=-1)
    for i in range(0, nodes.size - 1, 2):
        rr = r_end[i : i + 3]
        r = shape @ rr
        jac = slope @ rr
        out[i : i + 3] += (shape * (traction(r) * weight(r) * jac * w)[:, None]).sum(axis=0)
    return out


def _turned(amplitudes: np.ndarray, kind: str, theta: np.ndarray) -> np.ndarray:
    """The stresses of the frame of the root (Voigt) at the angles ``theta`` about the axis
    from the components of the meridian (``σ_rr, σ_θθ, σ_zz, τ_θz, τ_rz, τ_rθ``, their
    amplitudes in the harmonics of bending): ``p x 6`` amplitudes and ``p x q`` angles give
    ``p x q x 6``."""
    c, s = np.cos(theta), np.sin(theta)
    a = amplitudes[:, None, :]
    if kind == "bending":
        rr, tt, zz, rz = (a[..., k] * c for k in (0, 1, 2, 4))
        tz, rt = (a[..., k] * s for k in (3, 5))
    else:
        rr, tt, zz, tz, rz, rt = (np.broadcast_to(a[..., k], c.shape) for k in range(6))
    out = np.empty((*c.shape, 6))
    out[..., 0] = rr * c * c + tt * s * s - 2.0 * rt * s * c
    out[..., 1] = rr * s * s + tt * c * c + 2.0 * rt * s * c
    out[..., 2] = zz
    out[..., 3] = rz * s + tz * c
    out[..., 4] = rz * c - tz * s
    out[..., 5] = (rr - tt) * s * c + rt * (c * c - s * s)
    return out


@dataclass
class NotchField:
    """The elastic field of a notched bar under a unit nominal stress: of a round bar's net
    section, an axial stress ``σ_n = 4 F / (π d²)`` (``kind="axial"``), a torsion ``τ_n =
    16 T / (π d³)`` (``"torsion"``) or a bending ``σ_n = 32 M / (π d³)`` (``"bending"``, the
    tension side at ``θ = 0``); of a plate in its plane (``"plane"``, plane stress), the force
    over its net or gross width: ``displacements`` of the nodes of the ``mesh`` (in bending,
    the amplitudes ``(U, W, V)`` of its first harmonic), with its ``young`` modulus and
    ``poisson`` ratio."""

    mesh: MeridianMesh
    kind: str
    young: float
    poisson: float
    displacements: np.ndarray
    tables: dict = dataclasses.field(default_factory=dict, repr=False, compare=False)

    def stresses(self, elements, xi, eta) -> np.ndarray:
        """The stresses at the local points ``(xi, eta)`` of ``elements`` (one point each),
        in Voigt components of the frame of the section (``x`` radial or across the plate,
        ``y`` hoop or through its thickness, ``z`` axial: ``σ_rr, σ_θθ, σ_zz, τ_θz, τ_rz,
        τ_rθ``; in bending, the amplitudes of their harmonics, ``cos θ`` and, for ``τ_θz``
        and ``τ_rθ``, ``sin θ``)."""
        elements = np.asarray(elements, dtype=np.int64).reshape(-1)
        xi = np.asarray(xi, dtype=float).reshape(-1)
        eta = np.asarray(eta, dtype=float).reshape(-1)
        n, dxi, deta = _shape(xi, eta)  # p x 9
        coords = self.mesh.nodes[self.mesh.elements[elements]]  # p x 9 x 2
        jac = np.stack([np.einsum("pk,pkc->pc", dxi, coords),
                        np.einsum("pk,pkc->pc", deta, coords)], axis=-2)  # fmt: skip
        inv = np.linalg.inv(jac)
        grad = np.einsum("pka,pca->pkc", np.stack([dxi, deta], -1), inv)
        radius = np.einsum("pk,pk->p", n, coords[..., 0])
        b = _strains(self.kind, n, grad, np.maximum(radius, 1e-300))
        d = _elasticity(self.kind, self.young, self.poisson)
        nodes = self.mesh.elements[elements]
        per = _PER[self.kind]
        u = self.displacements.reshape(-1, per)[nodes].reshape(elements.size, 9 * per)
        s = np.einsum("ij,pjk,pk->pi", d, b, u)
        out = np.zeros((elements.size, 6))
        if self.kind == "axial":  # rr, zz, tt, rz
            out[:, 0], out[:, 1], out[:, 2], out[:, 4] = s[:, 0], s[:, 2], s[:, 1], s[:, 3]
        elif self.kind == "bending":  # rr, zz, tt, rz, rt, zt
            out[:, 0], out[:, 1], out[:, 2], out[:, 4] = s[:, 0], s[:, 2], s[:, 1], s[:, 3]
            out[:, 5], out[:, 3] = s[:, 4], s[:, 5]
        elif self.kind == "plane":  # xx, zz, xz
            out[:, 0], out[:, 2], out[:, 4] = s[:, 0], s[:, 1], s[:, 2]
        else:  # r-theta, z-theta
            out[:, 5], out[:, 3] = s[:, 0], s[:, 1]
        return out

    def bisector(self, depth) -> np.ndarray:
        """The stresses (``n x 6``, the frame of the root, at ``θ = 0``) at the ``depth``
        below the root in the plane of the notch."""
        depth = np.atleast_1d(np.asarray(depth, dtype=float))
        net = 0.5 * self.mesh.bar.net
        r = net - depth
        if np.any(depth < 0) or np.any(r < float(self.mesh.bar.left(0.0))):
            raise ValueError("NotchField: depths between the root and the other side")
        plane = self.mesh.nodes[self.mesh.plane, 0]
        corners = plane[0::2]
        segment = np.clip(np.searchsorted(corners, r, side="right") - 1, 0, corners.size - 2)
        # the elements of the first row, in the order of the plane's segments
        first_row = np.flatnonzero(np.isin(self.mesh.elements[:, 0], self.mesh.plane))
        order = np.argsort(self.mesh.nodes[self.mesh.elements[first_row, 0], 0])
        elements = first_row[order][segment]
        a, b = corners[segment], corners[segment + 1]
        xi = 2.0 * (r - a) / (b - a) - 1.0
        out = self.stresses(elements, xi, np.full(xi.shape, -1.0))
        if self.kind == "bending":  # the harmonics of sin θ vanish at θ = 0
            out[:, 3] = out[:, 5] = 0.0
        return out

    @property
    def peak(self) -> float:
        """The stress concentration factor of the root: its opening stress (tension,
        bending, plates) or its shear stress (torsion) over the nominal stress."""
        s = self.bisector(0.0)[0]
        return float(s[3]) if self.kind == "torsion" else float(s[2])

    def ball(self, radius: float, *, points: int = 8, turns: int = 24) -> np.ndarray:
        """The mean of the stress tensor (Voigt, frame of the root) over the part of the ball
        of ``radius`` about the root that a round bar holds: the meridian section integrated
        by Gauss' rule of ``points`` x ``points`` per element, the arc of each circle about the
        axis inside the ball by that of ``turns`` points (the components turned from the frame
        of the point's meridian to that of the root's)."""
        if self.kind == "plane":
            raise ValueError("NotchField: the volume method reads the balls of round bars")
        net = 0.5 * self.mesh.bar.net
        coords = self.mesh.nodes[self.mesh.elements]
        near = np.min(np.hypot(coords[..., 0] - net, coords[..., 1]), axis=1) <= radius + np.max(
            np.ptp(coords, axis=1), axis=1
        )
        elements = np.flatnonzero(near)
        xi, eta, w = _gauss(points)
        count = xi.size
        ids = np.repeat(elements, count)
        xi_all, eta_all = np.tile(xi, elements.size), np.tile(eta, elements.size)
        n, dxi, deta = _shape(xi_all, eta_all)
        c = self.mesh.nodes[self.mesh.elements[ids]]
        r = np.einsum("pk,pk->p", n, c[..., 0])
        z = np.einsum("pk,pk->p", n, c[..., 1])
        jr = np.einsum("pk,pk->p", dxi, c[..., 0]) * np.einsum("pk,pk->p", deta, c[..., 1])
        jr -= np.einsum("pk,pk->p", deta, c[..., 0]) * np.einsum("pk,pk->p", dxi, c[..., 1])
        # half the angle of the circle of radius r at height z within the ball
        with np.errstate(divide="ignore", invalid="ignore"):
            cosine = (r * r + net * net + z * z - radius * radius) / (2.0 * r * net)
        half = np.arccos(np.clip(cosine, -1.0, 1.0))
        weight = np.tile(w, elements.size) * jr * r
        inside = half > 0
        amplitudes = self.stresses(ids[inside], xi_all[inside], eta_all[inside])
        h, wt = half[inside], weight[inside]
        nodes, weights = np.polynomial.legendre.leggauss(turns)
        theta = h[:, None] * nodes[None, :]
        values = _turned(amplitudes, self.kind, theta)  # p x q x 6
        dtheta = h[:, None] * weights[None, :]
        total = np.einsum("p,pq,pqk->k", wt, dtheta, values)
        return total / np.sum(wt * 2.0 * h)


def notch_field(bar: NotchedBar, kind: str, *, young: float = 200e3, poisson: float = 0.3,
                mesh: MeridianMesh | None = None, ends: str = "traction",
                nominal: str = "net", **options) -> NotchField:  # fmt: skip
    """The elastic field of the notched ``bar`` under a unit nominal stress (:data:`KINDS`),
    by quadratic elements of its half section (:func:`meridian_mesh` with ``options``), the
    plane of the notch a plane of symmetry (``u_z = 0``, or ``u_θ = 0`` in torsion). A round
    bar's far end is loaded by the stresses of the unnotched bar (uniform, linear in the
    radius, or in bending linear across the section), its axis kept regular (``u_r = 0``,
    ``u_θ = 0``; in bending ``W = 0`` and ``U + V = 0``, and ``U = 0`` at the centre of the
    plane of the notch). A plate's far end is loaded by a uniform stress (``ends="traction"``,
    the plate held across at the corner of its other edge in the plane of the notch) or held
    in a grip that does not turn (``"clamped"``: ``u_x = 0``, ``u_z`` uniform); its
    ``nominal`` stress is the force over its ``"net"`` width (from the other edge, or the
    cutout, to the root) or its ``"gross"`` one (``D / 2``); with ``symmetric_outer`` its
    outer edge beyond the notch is held across (a plane of symmetry), with ``symmetric_axis``
    its other edge."""
    if kind not in KINDS:
        raise ValueError(f"notch_field: a load among {list(KINDS)}, got {kind!r}")
    if ends not in ("traction", "clamped") or nominal not in ("net", "gross"):
        raise ValueError("notch_field: ends 'traction' or 'clamped', nominal 'net' or 'gross'")
    mesh = meridian_mesh(bar, **options) if mesh is None else mesh
    xi, eta, w = _gauss(3)
    n, grad, radius, det = _geometry(mesh, xi, eta)
    if kind == "plane":
        weight = det * w[None, :]
    elif kind == "bending":
        weight = math.pi * radius * det * w[None, :]
    else:
        weight = 2.0 * math.pi * radius * det * w[None, :]
    b = _strains(kind, n, grad, radius)
    d = _elasticity(kind, young, poisson)
    local = np.einsum("mpik,ij,mpjl,mp->mkl", b, d, b, weight)
    per = _PER[kind]
    dofs = (mesh.elements[:, :, None] * per + np.arange(per)[None, None, :]).reshape(
        len(mesh.elements), -1
    )
    rows = np.repeat(dofs, dofs.shape[1], axis=1).ravel()
    cols = np.tile(dofs, (1, dofs.shape[1])).ravel()
    size = per * len(mesh.nodes)
    stiffness = sparse.csr_matrix((local.ravel(), (rows, cols)), shape=(size, size))
    force = np.zeros(size)
    prescribed = np.zeros(size)
    outer, net = 0.5 * bar.outer, 0.5 * bar.net
    transform = None
    if kind == "axial":
        force[per * mesh.end + 1] = _end_forces(mesh, lambda r: np.full_like(r, (net / outer) ** 2))
        fixed = np.concatenate([per * mesh.plane + 1, per * mesh.axis])
    elif kind == "torsion":
        torque = math.pi * bar.net**3 / 16.0
        polar = math.pi * bar.outer**4 / 32.0
        force[mesh.end] = _end_forces(mesh, lambda r: torque * r / polar)
        fixed = np.concatenate([mesh.plane, mesh.axis])
    elif kind == "bending":
        moment = math.pi * bar.net**3 / 32.0
        inertia = math.pi * bar.outer**4 / 64.0
        force[per * mesh.end + 1] = _end_forces(mesh, lambda r: moment * r / inertia,
                                                lambda r: math.pi * r)  # fmt: skip
        # on the axis V = -U: the dof of V replaced by that of U
        keep = np.setdiff1d(np.arange(size), per * mesh.axis + 2)
        column = {dof: k for k, dof in enumerate(keep)}
        rows_t = np.concatenate([keep, per * mesh.axis + 2])
        cols_t = np.concatenate([np.arange(keep.size),
                                 [column[per * node] for node in mesh.axis]])  # fmt: skip
        values = np.concatenate([np.ones(keep.size), -np.ones(mesh.axis.size)])
        transform = sparse.csr_matrix((values, (rows_t, cols_t)), shape=(size, keep.size))
        origin = mesh.axis[0]
        fixed_full = np.concatenate([per * mesh.plane + 1, per * mesh.axis + 1, [per * origin]])
        fixed = np.array([column[dof] for dof in fixed_full if dof in column])
    else:  # a plate in its plane
        left0 = float(bar.left(0.0))
        reference = (net - left0) if nominal == "net" else outer
        if ends == "traction":
            width = outer - float(bar.left(bar.half_length))
            force[per * mesh.end + 1] = _end_forces(mesh, lambda r: np.full_like(r, 1.0),
                                                    lambda r: np.ones_like(r))  # fmt: skip
            force *= reference / width
            fixed = [per * mesh.plane + 1]
            if not (bar.symmetric_outer or bar.symmetric_axis):  # held across at one point
                fixed.append([per * mesh.axis[0]])
        else:
            prescribed[per * mesh.end + 1] = 1.0
            fixed = [per * mesh.plane + 1, per * mesh.end, per * mesh.end + 1]
        if bar.symmetric_outer:
            heights = mesh.nodes[mesh.surface, 1]
            fixed.append(per * mesh.surface[heights >= bar._mouth()[1] - 1e-12])
        if bar.symmetric_axis:
            fixed.append(per * mesh.axis)
        fixed = np.unique(np.concatenate(fixed))
    reduced = stiffness if transform is None else (transform.T @ stiffness @ transform).tocsr()
    load = force if transform is None else transform.T @ force
    count = reduced.shape[0]
    free = np.setdiff1d(np.arange(count), fixed)
    q = np.zeros(count)
    if kind == "plane" and ends == "clamped":
        q[fixed] = prescribed[fixed]
        rhs = load[free] - reduced[free][:, fixed] @ q[fixed]
    else:
        rhs = load[free]
    q[free] = sparse_linalg.spsolve(reduced[free][:, free].tocsc(), rhs)
    u = q if transform is None else transform @ q
    if kind == "plane" and ends == "clamped":  # scaled to a unit nominal stress
        reaction = float((stiffness @ u)[per * mesh.end + 1].sum())
        left0 = float(bar.left(0.0))
        reference = (net - left0) if nominal == "net" else outer
        u = u * (reference / reaction)
    return NotchField(mesh=mesh, kind=kind, young=float(young), poisson=float(poisson),
                      displacements=u)  # fmt: skip


# -- the specimens -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Specimen:
    """The notched bar of the tests of a ``family`` of the record, for a ``material`` in the
    publication of its ``reference``: its ``bar`` (round, or a ``plate`` whose nominal
    stress is over its ``"net"`` or ``"gross"`` width and whose ends are loaded by a
    ``"traction"`` or held ``"clamped"``), the axial load ``ratio`` of its tests where a
    family holds two geometries told apart by it, and the ``label`` of its drawing."""

    material: str
    reference: str
    family: str
    bar: NotchedBar
    ratio: float | None = None
    label: str = ""
    plate: bool = False
    nominal: str = "net"
    ends: str = "traction"


def _family(material, reference, families, bar, label, **options) -> tuple:
    return tuple(Specimen(material, reference, family, bar, label=label, **options)
                 for family in families)  # fmt: skip


_SN12 = NotchedBar(24.0, 12.0, 90.0, 0.1)
_BN12 = NotchedBar(24.0, 12.0, 0.0, 4.0)
_SN13 = NotchedBar(25.0, 13.0, 90.0, 0.1)
_BT = "B+T_PHI{}°_LAM_rad3__{}_RHO{}_Dnet"

#: The notched specimens of the tests of the record (see the module)
#:
#: :meta hide-value:
SPECIMENS = (
    Specimen("42CrMo4_QT", SANTUS_2018, "Sharp_axial", NotchedBar(20.0, 14.0, 90.0, 0.21),
             label="Santus et al. 2018, Fig. 4"),
    Specimen("42CrMo4_QT", BENEDETTI_2022, "Sharp_axial", NotchedBar(20.0, 14.0, 60.0, 0.120),
             label="Benedetti et al. 2022, Fig. 10 (b)"),
    Specimen("42CrMo4_QT", BENEDETTI_2022, "Sharp_torsion",
             NotchedBar(30.0, 22.5, 60.0, 0.157), label="Benedetti et al. 2022, Fig. 10 (d)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_axial", NotchedBar(20.0, 14.0, 60.0, 0.30),
             ratio=-1.0, label="Pedranz et al. 2023, Fig. 3 (c)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_axial", NotchedBar(20.0, 14.0, 90.0, 0.22),
             ratio=0.1, label="Pedranz et al. 2023, Fig. 3 (i)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_torsion", NotchedBar(18.6, 14.0, 60.0, 0.23),
             label="Pedranz et al. 2023, Fig. 3 (d)"),
    Specimen("GJS600", PEDRANZ_2023, "Sharp_multi", NotchedBar(20.0, 14.0, 60.0, 0.23),
             label="Pedranz et al. 2023, Fig. 3 (e)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_axial", NotchedBar(20.0, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (f)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_torsion", NotchedBar(18.6, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (g)"),
    Specimen("GJS600", PEDRANZ_2023, "Blunt_multi", NotchedBar(20.0, 14.0, 60.0, 1.0),
             label="Pedranz et al. 2023, Fig. 3 (h)"),
    *_family("Ti6Al4V", MENEGHETTI_2018, ("Axial_SN_RHO0.1_Dnet", "Torsion_SN_RHO0.1_Dnet"),
             _SN13, "Meneghetti et al. 2018, Fig. 3 (b)"),
    *_family("Ti6Al4V", MENEGHETTI_2018,
             ("BENDING_SN_RHO0.1_Dnet", "TORSION_SN_RHO0.1_Dnet", _BT.format(0, "SN", 0.1),
              _BT.format(90, "SN", 0.1)), _SN12, "Meneghetti et al. 2018, Fig. 3 (a), sharp"),
    *_family("Ti6Al4V", MENEGHETTI_2018,
             ("BENDING_BN_RHO4_Dnet", "TORSION_BN_RHO4_Dnet", _BT.format(0, "BN", 4),
              _BT.format(90, "BN", 4)), _BN12, "Meneghetti et al. 2018, Fig. 3 (a), blunt"),
    *_family("En3B", SUSMEL_2008, ("TSN", "r03_iP", "r03_ofP"),
             NotchedBar(8.0, 5.0, 60.0, 0.2), "Susmel & Taylor 2008, Fig. 8 (a), 0.2 mm"),
    *_family("En3B", SUSMEL_2008, ("r125_iP", "r125_ofP"),
             NotchedBar(8.0, 5.0, 60.0, 1.25), "Susmel & Taylor 2008, Fig. 8 (a), 1.25 mm"),
    *_family("En3B", SUSMEL_2008, ("r4_iP", "r4_oP", "r4_ofP"),
             NotchedBar(8.0, 5.0, 60.0, 4.0), "Susmel & Taylor 2008, Fig. 8 (a), 4 mm"),
    Specimen("En3B", SUSMEL_2007, "V_notch", NotchedBar(50.0, 42.0, 60.0, 0.12, length=75.0),
             label="Susmel & Taylor 2007, Fig. 5", plate=True, nominal="gross"),
    Specimen("En3B", SUSMEL_2007, "U_notch", NotchedBar(50.0, 40.0, 0.0, 1.5, length=75.0),
             label="Susmel & Taylor 2007, Fig. 5", plate=True, nominal="gross"),
    Specimen("En3B", SUSMEL_2007, "Hole_8mm",
             NotchedBar(25.0, 17.0, 0.0, 4.0, length=75.0, symmetric_outer=True),
             label="Susmel & Taylor 2007, Fig. 5", plate=True, nominal="gross"),
    Specimen("En3B", SUSMEL_2007, "Hole_3_5mm",
             NotchedBar(25.0, 21.5, 0.0, 1.75, length=75.0, symmetric_outer=True),
             label="Susmel & Taylor 2007, Fig. 5", plate=True, nominal="gross"),
    Specimen("AISI316L", BRAUN_2024, "V_notched",
             NotchedBar(28.0, 20.0, 135.0, 0.05, length=60.0, cutout=(30.0, 4.0)),
             label="Braun et al. 2024, Fig. 2", plate=True),
    Specimen("AISI316L", BRAUN_2024, "U_notched",
             NotchedBar(28.0, 20.0, 0.0, 2.0, length=60.0, cutout=(30.0, 4.0)),
             label="Braun et al. 2024, Fig. 2", plate=True),
)  # fmt: skip


def _ratio(wave) -> float:
    low, high = wave.mean - wave.amplitude, wave.mean + wave.amplitude
    return low / high if high != 0.0 else -math.inf


def specimen_of(test) -> Specimen | None:
    """The specimen of a notched test of the record (:data:`SPECIMENS`), or None."""
    for spec in SPECIMENS:
        if (test.material == spec.material and test.reference.strip().startswith(spec.reference)
                and test.family == spec.family):  # fmt: skip
            if spec.ratio is None or abs(_ratio(test.axial) - spec.ratio) < 0.05:
                return spec
    return None


class _Fields(dict):
    """The fields of a specimen by load, each solved when first asked for (on one mesh)."""

    def __init__(self, spec: Specimen, young: float, poisson: float) -> None:
        super().__init__()
        self.spec, self.young, self.poisson = spec, young, poisson
        self.mesh = meridian_mesh(spec.bar)

    def __missing__(self, kind: str) -> NotchField:
        if self.spec.plate and kind != "axial":
            raise KeyError(f"{self.spec.family}: a plate is loaded in tension only")
        solved = notch_field(self.spec.bar, "plane" if self.spec.plate else kind,
                             young=self.young, poisson=self.poisson, mesh=self.mesh,
                             ends=self.spec.ends, nominal=self.spec.nominal)  # fmt: skip
        self[kind] = solved
        return solved


@functools.lru_cache(maxsize=64)
def specimen_fields(spec: Specimen | NotchedBar, young: float | None = None,
                    poisson: float | None = None) -> dict:  # fmt: skip
    """The fields of ``spec`` under a unit nominal ``"axial"`` load (a plate's in its plane),
    a ``"torsion"`` and a ``"bending"`` (round bars), solved on one mesh when first asked
    for and kept; with the elastic constants of its publication (:data:`ELASTIC`) unless
    given. A bare bar is read as a round one."""
    if isinstance(spec, NotchedBar):
        spec = Specimen("", "", "", spec)
    if young is None or poisson is None:
        young, poisson = ELASTIC.get(spec.reference, (200e3, 0.3))
    return _Fields(spec, float(young), float(poisson))


def read(field: NotchField, distance: CriticalDistance | None) -> np.ndarray:
    """The stress tensor (Voigt, the frame of the root) that a method reads in ``field``: at
    the root without a ``distance``, at ``L/2`` along the bisector, its mean over ``2L``
    along it, or over the ball of radius ``1.54 L`` that a round bar holds."""
    if distance is None:
        return field.bisector(0.0)[0]
    if distance.method == "volume":
        return field.ball(distance.reach)
    return distance.along(lambda points: field.bisector(points[:, 0]), [0.0, 0.0, 0.0],
                          [1.0, 0.0, 0.0], samples=48)  # fmt: skip


# -- the lengths -------------------------------------------------------------------------------


@dataclass
class Lengths:
    """The critical distances of a material in finite life: at the ``lives`` of a grid, the
    ``lengths`` that the ``method`` finds and the ``strength`` it reads there (that of the
    plain curve, or the intrinsic one of two notches), for the load ``kind``."""

    lives: np.ndarray
    lengths: np.ndarray
    strength: np.ndarray
    method: str
    kind: str

    def __call__(self, cycles) -> np.ndarray:
        """The lengths at ``cycles``: interpolated in ``log`` between the lives of the grid,
        held beyond them."""
        logs = np.log10(np.clip(np.asarray(cycles, dtype=float), self.lives[0], self.lives[-1]))
        return 10.0 ** np.interp(logs, np.log10(self.lives), np.log10(self.lengths))

    def distance(self, cycles: float) -> CriticalDistance:
        return CriticalDistance(float(self(cycles)), self.method)

    def curve(self) -> SNCurve:
        """Basquin's line through the strengths read (least squares on their logarithms),
        given at the reference life of 2 × 10⁶ cycles."""
        slope, intercept = np.polyfit(np.log10(self.strength), np.log10(self.lives), 1)
        log_c, m = intercept, -slope
        return SNCurve(strength=float(10.0 ** ((log_c - math.log10(2e6)) / m)), slope=float(m))


def _component(kind: str) -> int:
    """The Voigt component read in the inverse searches: the opening stress ``σ_zz`` in
    tension, bending and plates, the shear ``τ_θz`` in torsion."""
    return 3 if kind == "torsion" else 2


def lengths_from_plain(plain: SNCurve, notched: SNCurve, field: NotchField, lives, *,
                       method: str = "point") -> Lengths:  # fmt: skip
    """The lengths at which ``method`` reads the plain strength ``plain(N)`` in ``field`` (a
    unit nominal load of the notch) under the notched strength ``notched(N)``, at ``lives``."""
    lives = np.asarray(lives, dtype=float)
    index = _component(field.kind)
    lengths = np.array([
        inverse_length(lambda length, n=n: float(notched.stress(n)) * read(
            field, CriticalDistance(length, method))[index], float(plain.stress(n)),
            lower=1e-3, upper=1.0)
        for n in lives
    ])  # fmt: skip
    strength = np.array([float(plain.stress(n)) for n in lives])
    return Lengths(lives, lengths, strength, method, field.kind)


def lengths_from_notches(sharp: SNCurve, blunt: SNCurve, sharp_field: NotchField,
                         blunt_field: NotchField, lives, *,
                         method: str = "point") -> Lengths:  # fmt: skip
    """The lengths and the strengths at which ``method`` reads one stress in the fields of a
    sharp and a blunt notch, each under its nominal strength at ``lives``."""
    lives = np.asarray(lives, dtype=float)
    index = _component(sharp_field.kind)
    found = [
        two_notches(
            lambda length, n=n: float(sharp.stress(n)) * read(
                sharp_field, CriticalDistance(length, method))[index],
            lambda length, n=n: float(blunt.stress(n)) * read(
                blunt_field, CriticalDistance(length, method))[index],
            lower=1e-3, upper=1.0)
        for n in lives
    ]  # fmt: skip
    lengths, strength = (np.array(values) for values in zip(*found, strict=True))
    return Lengths(lives, lengths, strength, method, sharp_field.kind)


# -- the calibrations --------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    """How the lengths and the curves of a series are found: the families of its tests in
    tension (``axial``) and in torsion that give them, a plain one and a notched one, or two
    notches (``notches``: the sharp then the blunt), at the load ``ratio``. Where the record
    lacks a family's tests, its median curve is taken from the paper (``curves``, by family,
    load and ratio) over the lives the paper's tests spanned (``span``), its notch from
    ``bars`` (by family). ``uniaxial``: the series is predicted by the plain curve of the
    tests' own load ratio, without a criterion."""

    material: str
    reference: str
    axial: tuple[str, str]
    torsion: tuple[str, str] | None
    notches: bool = False
    ratio: float = -1.0
    curves: tuple = ()
    span: tuple[float, float] | None = None
    uniaxial: bool = False


#: Published median curves (amplitudes, MPa, at their reference lives) of the series whose
#: calibrating tests the record does not hold: (reference, family, load, ratio, curve)
PUBLISHED = (
    # Meneghetti et al. (2018), Table 3: plain bars of Ti-6Al-4V, the ranges halved, N_A = 2 × 10⁶
    (MENEGHETTI_2018, "Axial Plain", "axial", -1.0, SNCurve(507.0, 50.0, cycles=2e6)),
    (MENEGHETTI_2018, "Torsional Plain", "torsion", -1.0, SNCurve(447.0, 22.0, cycles=2e6)),
    # Susmel & Taylor (2008), Table 4: plain and V-notched (0.2 mm) bars of En3B, N_A = 10⁶
    (SUSMEL_2008, "Plain_axial", "axial", -1.0, SNCurve(345.9, 19.7, cycles=1e6)),
    (SUSMEL_2008, "Plain_torsion", "torsion", -1.0, SNCurve(268.3, 18.7, cycles=1e6)),
    (SUSMEL_2008, "Sharp_axial", "axial", -1.0, SNCurve(110.2, 3.75, cycles=1e6)),
    (SUSMEL_2008, "TSN", "torsion", -1.0, SNCurve(170.0, 7.7, cycles=1e6)),
    # Susmel & Taylor (2007), Table 2: plain and V-notched plates of En3B, N_A = 2 × 10⁶
    (SUSMEL_2007, "Plain_axial", "axial", -1.0, SNCurve(197.5, 9.34, cycles=2e6)),
    (SUSMEL_2007, "Plain_axial", "axial", 0.1, SNCurve(144.3, 5.61, cycles=2e6)),
    (SUSMEL_2007, "V_notch", "axial", -1.0, SNCurve(48.0, 3.71, cycles=2e6)),
    (SUSMEL_2007, "V_notch", "axial", 0.1, SNCurve(33.3, 3.73, cycles=2e6)),
)
#: The notches of the published notched curves
PUBLISHED_BARS = {(SUSMEL_2008, "Sharp_axial"): "TSN"}

#: The series of tests, and how the lengths and the curves of each are found
CALIBRATIONS = (
    Calibration("42CrMo4_QT", SANTUS_2018, ("Plain_axial", "Sharp_axial"), None),
    Calibration("42CrMo4_QT", BENEDETTI_2022, ("Plain_axial", "Sharp_axial"),
                ("Plain_torsion", "Sharp_torsion")),
    Calibration("GJS600", PEDRANZ_2023, ("Sharp_axial", "Blunt_axial"),
                ("Sharp_torsion", "Blunt_torsion"), notches=True),
    Calibration("Ti6Al4V", MENEGHETTI_2018, ("Axial Plain", "Axial_SN_RHO0.1_Dnet"),
                ("Torsional Plain", "Torsion_SN_RHO0.1_Dnet"),
                curves=("Axial Plain", "Torsional Plain")),
    Calibration("En3B", SUSMEL_2008, ("Plain_axial", "Sharp_axial"), ("Plain_torsion", "TSN"),
                curves=("Plain_axial", "Plain_torsion", "Sharp_axial", "TSN"),
                span=(1e4, 1e6)),
    Calibration("En3B", SUSMEL_2007, ("Plain_axial", "V_notch"), None, ratio=-1.0,
                curves=("Plain_axial", "V_notch"), span=(1e4, 2e6), uniaxial=True),
    Calibration("En3B", SUSMEL_2007, ("Plain_axial", "V_notch"), None, ratio=0.1,
                curves=("Plain_axial", "V_notch"), span=(1e4, 2e6), uniaxial=True),
    Calibration("AISI316L", BRAUN_2024, ("Plain_axial", "V_notched"), None, ratio=0.0,
                uniaxial=True),
)  # fmt: skip


def _of_ratio(test, kind: str, ratio: float) -> bool:
    """Whether the cycle of ``test`` in its one load ``kind`` has the load ``ratio``."""
    axial, shear = test.amplitudes
    if kind == "axial":
        if not (axial > 0 and shear == 0):
            return False
        wave = test.axial
    else:
        if not (shear > 0 and axial == 0):
            return False
        wave = test.shear
    return abs(_ratio(wave) - ratio) < 0.05


def _fully_reversed(tests, family: str, kind: str, ratio: float = -1.0) -> list:
    return [t for t in tests if t.family == family and _of_ratio(t, kind, ratio)]


def _median(tests, kind: str, draws: int) -> SNCurve:
    stress = [t.amplitudes[0] if kind == "axial" else t.amplitudes[1] for t in tests]
    fit = fit_sn(stress, [t.cycles for t in tests], [t.runout for t in tests], draws=draws)
    return fit.median


def _span(*groups) -> tuple[float, float]:
    """The lives that the failures of every group reach: from the largest of their shortest
    to the smallest of their longest."""
    low = max(min(t.cycles for t in g if not t.runout) for g in groups)
    high = min(max(t.cycles for t in g if not t.runout) for g in groups)
    return (low, high) if low < high else (high, low)


@dataclass
class Series:
    """A calibrated series: its ``calibration``, the ``lengths`` of each load (``"axial"``,
    ``"torsion"``), the curves the criteria take (``bending``, ``torsion``: plain or
    intrinsic), the tests that gave the lengths of each load (``used``, by load) and those
    that gave the curves (``curves_used``)."""

    calibration: Calibration
    lengths: dict
    bending: SNCurve | None
    torsion: SNCurve | None
    used: dict
    curves_used: list

    def calibrated(self, test, reading: str) -> bool:
        """Whether ``test`` gave what the ``reading`` takes: the curves, and the lengths of
        mode I (``"mode I"``) or of both modes (``"modes"``)."""
        if test in self.curves_used:
            return True
        if reading == "root":
            return False
        loads = ("axial",) if reading == "mode I" else ("axial", "torsion")
        return any(test in self.used.get(load, ()) for load in loads)


def _published(calibration: Calibration, family: str, kind: str) -> SNCurve | None:
    if family not in calibration.curves:
        return None
    for reference, name, load, ratio, curve in PUBLISHED:
        if (reference == calibration.reference and name == family and load == kind
                and ratio == calibration.ratio):  # fmt: skip
            return curve
    raise KeyError(f"{calibration.reference}: no published curve of {family} ({kind})")


def _specimen_named(calibration: Calibration, family: str) -> Specimen:
    family = PUBLISHED_BARS.get((calibration.reference, family), family)
    for spec in SPECIMENS:
        if (
            spec.reference == calibration.reference
            and spec.family == family
            and (spec.ratio is None or spec.ratio == calibration.ratio)
        ):
            return spec
    raise KeyError(f"{calibration.reference}: no specimen of the family {family!r}")


def calibrate(tests, calibration: Calibration, *, method: str = "point", draws: int = 2000,
              grid: int = 13) -> Series:  # fmt: skip
    """The lengths of a series (:data:`CALIBRATIONS`) on a grid of ``grid`` lives over those
    its tests reach (or that its published curves span), and the curves of its criteria."""
    members = [t for t in tests if t.material == calibration.material
               and t.reference.strip().startswith(calibration.reference)]  # fmt: skip
    lengths, curves, used, curves_used = {}, {}, {}, []
    for kind, pair in (("axial", calibration.axial), ("torsion", calibration.torsion)):
        if pair is None:
            continue
        found, groups = [], []
        for family in pair:
            curve = _published(calibration, family, kind)
            group = _fully_reversed(members, family, kind, calibration.ratio)
            if curve is None:
                if len(group) < 3:
                    raise ValueError(f"{calibration.material}: three tests at least of {family}")
                curve = _median(group, kind, draws)
                groups.append(group)
            found.append(curve)
            used.setdefault(kind, []).extend(group)
        first_curve, second_curve = found
        if calibration.span is not None:
            low, high = calibration.span
        else:
            low, high = _span(*groups)
        lives = np.logspace(math.log10(low), math.log10(high), grid)
        if calibration.notches:
            sharp, blunt = (_specimen_named(calibration, family) for family in pair)
            lengths[kind] = lengths_from_notches(
                first_curve, second_curve, specimen_fields(sharp)[kind],
                specimen_fields(blunt)[kind], lives, method=method)  # fmt: skip
            curves[kind] = lengths[kind].curve()
            curves_used += used[kind]
        else:
            notch = specimen_fields(_specimen_named(calibration, pair[1]))[kind]
            lengths[kind] = lengths_from_plain(first_curve, second_curve, notch, lives,
                                               method=method)  # fmt: skip
            curves[kind] = first_curve
            curves_used += [t for t in used[kind] if t.family == pair[0]]
    return Series(calibration, lengths, curves.get("axial"), curves.get("torsion"), used,
                  curves_used)  # fmt: skip


# -- the lives ---------------------------------------------------------------------------------

#: The lengths (mm) of the tables from which the tensors read at a length are interpolated
_LENGTHS = np.logspace(-3.5, 0.5, 161)


def reader(field: NotchField, method: str):
    """The tensors that ``method`` reads in ``field`` as a function of the length (tests x 6
    for an array of lengths): interpolated in ``log L`` in a table of :data:`_LENGTHS`, kept
    with the field once made. Along the bisector the table stops at the longest length whose
    reach (``L / 2``, ``2 L``) the ligament holds (to the other edge, the cutout or the axis),
    the reading of a longer one that of the longest."""
    if method not in field.tables:
        lengths = _LENGTHS
        if method != "volume":
            bar = field.mesh.bar
            room = 0.5 * bar.net - float(bar.left(0.0))
            lengths = _LENGTHS[REACH[method] * _LENGTHS <= room]
        field.tables[method] = (lengths, np.array(
            [read(field, CriticalDistance(length, method)) for length in lengths]))  # fmt: skip
    lengths, table = field.tables[method]
    logs = np.log10(lengths)

    def at(values) -> np.ndarray:
        where = np.log10(np.clip(np.asarray(values, dtype=float), lengths[0], lengths[-1]))
        return np.stack([np.interp(where, logs, table[:, c]) for c in range(6)], axis=-1)

    return at


def _local(history: np.ndarray, axial: np.ndarray, torsion: np.ndarray) -> np.ndarray:
    """The stresses read (steps x tests x 6) from the nominal histories (steps x tests x 6:
    ``σ_x`` the axial or bending stress, ``τ_xy`` the shear) and the tensors read under unit
    nominal loads (tests x 6)."""
    return history[..., 0:1] * axial[None] + history[..., 5:6] * torsion[None]


def _lives_at_lengths(law: FiniteLife, history: np.ndarray, tensors) -> np.ndarray:
    """The lives of the tests (``history``: steps x tests x 6) whose stresses are read at the
    lengths of their lives, ``tensors(i, N)`` the tensors that test ``i`` reads under a unit
    tension and a unit torsion at the lengths of the life ``N``. The utilization of the
    criterion at ``N`` of the stresses read at ``L(N)`` grows with ``N`` (its limits fall,
    the reading nears the root): the life is its one root, found by Brent's method on
    ``log N`` within the lives where the criterion has a meaning (:attr:`FiniteLife.span`);
    the shortest of the lives searched where it is above 1 there at once, infinite where it
    stays below 1 up to the longest, NaN beyond a span narrower than the lives searched."""
    count = history.shape[1]
    first, last = law.span
    narrowed_low = first > law.lowest * (1.0 + 1e-9)
    narrowed_high = last < law.highest * (1.0 - 1e-9)
    out = np.empty(count)
    for i in range(count):

        def excess(log_life: float, i: int = i) -> float:
            life = 10.0**log_life
            axial, torsion = tensors(i, life)
            local = history[:, i, 0:1] * axial[None] + history[:, i, 5:6] * torsion[None]
            criterion = law.at(life)
            return float(criterion.equivalent(local[:, None, :])[0]) / criterion.limit - 1.0

        low, high = math.log10(first), math.log10(last)
        if excess(low) >= 0.0:
            out[i] = math.nan if narrowed_low else law.lowest
        elif excess(high) < 0.0:
            out[i] = math.nan if narrowed_high else math.inf
        else:
            out[i] = 10.0 ** optimize.brentq(excess, low, high, xtol=1e-6)
    return out


def notched_life_ratios(tests, criteria=LIFE_CRITERIA, *, method: str = "point",
                        steps: int = 72, draws: int = 2000) -> list[dict]:  # fmt: skip
    """The predicted and measured lives of the notched tests of the series of
    :data:`CALIBRATIONS`: for each criterion (``"uniaxial"``, the plain curve of the test's
    load ratio, for the series in tension alone) and each way of reading
    (:data:`READINGS`), rows of the ``material``, ``reference``, ``family``, ``specimen``,
    ``kind``, measured life (``cycles``, ``runout``), ``criterion``, ``reading``,
    ``predicted`` life, its ``ratio`` to the measured one, whether the test gave the lengths
    or the curves (``calibrated``; at the root, the curves only), and the ``reason`` where no
    life is found within those searched."""
    rows = []
    for calibration in CALIBRATIONS:
        members = [t for t in tests if t.notched and t.material == calibration.material
                   and t.reference.strip().startswith(calibration.reference)
                   and specimen_of(t) is not None]  # fmt: skip
        if calibration.uniaxial:
            members = [t for t in members if _of_ratio(t, "axial", calibration.ratio)]
        if (calibration.torsion is None and not calibration.uniaxial) or not members:
            continue
        series = calibrate(tests, calibration, method=method, draws=draws)
        lives = np.array([t.cycles for t in members])
        lowest, highest = 0.1 * lives.min(), 100.0 * lives.max()
        if calibration.uniaxial:
            for reading in ("root", "mode I"):
                rows += _uniaxial(series, members, reading, method, lowest, highest)
            continue
        groups: dict[int, list] = {}
        for test in members:
            groups.setdefault(test.history(steps).shape[0], []).append(test)
        for name in criteria:
            try:
                law = FiniteLife(name, bending=series.bending, torsion=series.torsion,
                                 lowest=lowest, highest=highest)  # fmt: skip
            except ValueError as exc:
                rows += [_row(test, series, name, reading, math.nan, str(exc))
                         for test in members for reading in READINGS]  # fmt: skip
                continue
            for reading in READINGS:
                if reading == "modes" and "torsion" not in series.lengths:
                    continue
                for group in groups.values():
                    rows += _judge(law, series, group, reading, method, steps)
    return rows


def _loads(test) -> tuple[str, str]:
    """The loads of the fields that a test's axial stress and shear read."""
    return ("bending" if test.bending else "axial"), "torsion"


def _judge(law, series, tests, reading, method, steps) -> list[dict]:
    """The rows of a group of tests of one length of history, judged by ``law``."""
    history = np.stack([t.history(steps) for t in tests], axis=1)
    fields = [specimen_fields(specimen_of(t)) for t in tests]
    axial_kinds = [_loads(t)[0] for t in tests]
    if reading == "root":
        axial = np.stack([read(f[k], None) for f, k in zip(fields, axial_kinds, strict=True)])
        torsion = np.stack([read(f["torsion"], None) if t.amplitudes[1] > 0 else np.zeros(6)
                            for f, t in zip(fields, tests, strict=True)])  # fmt: skip
        predicted = law.life(_local(history, axial, torsion))
    else:
        axial_readers = [reader(f[k], method) if t.amplitudes[0] > 0 else None
                         for f, k, t in zip(fields, axial_kinds, tests, strict=True)]  # fmt: skip
        torsion_readers = [reader(f["torsion"], method) if t.amplitudes[1] > 0 else None
                           for f, t in zip(fields, tests, strict=True)]  # fmt: skip
        first = series.lengths["axial"]
        second = first if reading == "mode I" else series.lengths["torsion"]

        def tensors(i: int, life: float):
            axial, torsion = axial_readers[i], torsion_readers[i]
            return (np.zeros(6) if axial is None else axial(first(life)),
                    np.zeros(6) if torsion is None else torsion(second(life)))  # fmt: skip

        predicted = _lives_at_lengths(law, history, tensors)
    rows = []
    for test, life in zip(tests, predicted, strict=True):
        life, reason = _bounded(float(life), law.lowest)
        rows.append(_row(test, series, law.criterion, reading, life, reason))
    return rows


def _bounded(life: float, lowest: float) -> tuple[float, str | None]:
    if np.isnan(life):
        return life, "beyond the lives where the criterion has a meaning"
    if np.isinf(life):
        return life, "longer than the longest life searched"
    if life <= lowest * (1.0 + 1e-9):
        return math.nan, "shorter than the shortest life searched"
    return life, None


def _uniaxial(series: Series, tests, reading: str, method: str, lowest: float,
              highest: float) -> list[dict]:  # fmt: skip
    """The rows of tests in tension alone predicted by the plain curve of their load ratio:
    the life at which the opening stress read (at the root, or at the length of that life)
    under the test's nominal amplitude is the plain strength."""
    plain = series.bending
    lengths = series.lengths["axial"]
    rows = []
    for test in tests:
        field = specimen_fields(specimen_of(test))["axial"]
        amplitude = test.amplitudes[0]
        at = reader(field, method) if reading != "root" else None
        root = read(field, None)[2]

        def gap(log_life: float, at=at, root=root, amplitude=amplitude) -> float:
            life = 10.0**log_life
            factor = root if at is None else float(at(lengths(life))[2])
            return math.log(amplitude * factor) - math.log(float(plain.stress(life)))

        low, high = math.log10(lowest), math.log10(highest)
        if gap(low) >= 0.0:
            life, reason = math.nan, "shorter than the shortest life searched"
        elif gap(high) < 0.0:
            life, reason = math.inf, "longer than the longest life searched"
        else:
            for _ in range(60):
                mid = 0.5 * (low + high)
                low, high = (mid, high) if gap(mid) < 0.0 else (low, mid)
            life, reason = 10.0**high, None
        rows.append(_row(test, series, "uniaxial", reading, life, reason))
    return rows


def _row(test, series: Series, criterion, reading, predicted, reason) -> dict:
    calibration = series.calibration
    row = {
        "material": calibration.material, "reference": calibration.reference,
        "family": test.family, "specimen": test.specimen, "kind": test.kind,
        "cycles": test.cycles, "runout": test.runout, "criterion": criterion,
        "reading": reading, "predicted": predicted,
        "ratio": predicted / test.cycles if np.isfinite(predicted) else math.nan,
        "calibrated": series.calibrated(test, reading or "root"),
    }  # fmt: skip
    if reason is not None:
        row["reason"] = reason
    return row


# -- the lengths of Santus et al. (2018) ---------------------------------------------------------

#: The fatigue limits of 42CrMo4+QT at 10⁷ cycles (P50, stress amplitudes, MPa) of Santus et
#: al. (2018, Table 2), by load ratio
SANTUS_LIMITS = {-1.0: {"plain": 390.0, "blunt": 163.0, "sharp": 87.5},
                 0.1: {"plain": 337.0, "blunt": 119.0, "sharp": 80.5}}  # fmt: skip
#: The thresholds of long cracks they measured (MPa √m, ranges), by load ratio
SANTUS_THRESHOLDS = {-1.0: 9.1, 0.1: 7.2}
#: The lengths of their line and point methods (mm, Table 3), by load ratio and notch
SANTUS_LENGTHS = {(-1.0, "sharp"): (0.0273, 0.0505), (-1.0, "blunt"): (0.0970, 0.1836),
                  (0.1, "sharp"): (0.0367, 0.0671), (0.1, "blunt"): (0.0078, 0.0063)}  # fmt: skip
#: Their notched bars: 90°, the sharp notch's radius as measured
SANTUS_BARS = {"sharp": NotchedBar(20.0, 14.0, 90.0, 0.21),
               "blunt": NotchedBar(20.0, 14.0, 90.0, 1.0)}  # fmt: skip


def santus_lengths(methods=("line", "point", "volume")) -> list[dict]:
    """The lengths found by the inverse search from the fatigue limits of Santus et al.
    (:data:`SANTUS_LIMITS`) in the fields of their bars, beside theirs and El Haddad's
    length of the threshold: rows of the load ``ratio``, the ``notch``, its stress
    concentration factor ``kt``, the ``method``, the ``length`` found (mm), the
    ``published`` one (line and point) and ``threshold`` (El Haddad's)."""
    young, poisson = ELASTIC[SANTUS_2018]
    rows = []
    for ratio, limits in SANTUS_LIMITS.items():
        threshold = 1e3 * critical_length(SANTUS_THRESHOLDS[ratio], 2.0 * limits["plain"])
        for notch, bar in SANTUS_BARS.items():
            field = specimen_fields(bar, young, poisson)["axial"]
            for method in methods:
                length = inverse_length(
                    lambda length, m=method, f=field, s=limits[notch]: s * read(
                        f, CriticalDistance(length, m))[2],
                    limits["plain"], lower=1e-3, upper=1.0)  # fmt: skip
                published = dict(zip(("line", "point"), SANTUS_LENGTHS[(ratio, notch)],
                                     strict=True)).get(method, math.nan)  # fmt: skip
                rows.append({"ratio": ratio, "notch": notch, "kt": field.peak, "method": method,
                             "length": length, "published": published,
                             "threshold": threshold})  # fmt: skip
    return rows


__all__ = [
    "BENEDETTI_2022",
    "BRAUN_2024",
    "CALIBRATIONS",
    "ELASTIC",
    "KINDS",
    "LIFE_CRITERIA",
    "MENEGHETTI_2018",
    "PEDRANZ_2023",
    "PUBLISHED",
    "PUBLISHED_BARS",
    "READINGS",
    "SANTUS_2018",
    "SANTUS_BARS",
    "SANTUS_LENGTHS",
    "SANTUS_LIMITS",
    "SANTUS_THRESHOLDS",
    "SOURCES",
    "SPECIMENS",
    "SUSMEL_2007",
    "SUSMEL_2008",
    "Calibration",
    "Lengths",
    "MeridianMesh",
    "NotchField",
    "NotchedBar",
    "Series",
    "Specimen",
    "calibrate",
    "lengths_from_notches",
    "lengths_from_plain",
    "meridian_mesh",
    "notch_field",
    "notched_life_ratios",
    "read",
    "reader",
    "santus_lengths",
    "specimen_fields",
    "specimen_of",
]
