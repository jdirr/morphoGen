"""The response of a clamped panel, sandwich or solid, to an impulse (a blast), by the three
stages of Fleck & Deshpande (2004) and Qiu, Deshpande & Fleck (2004), at once.

1. The impulse sets the front face in motion, alone: ``v0 = I / m_f``.
2. The core is crushed between the front face, that runs, and the back one, that it drags,
   until the whole section moves at one velocity (:func:`crush_core`): a shock runs through
   the core, which densifies behind it; the energy lost is that of the two bodies that
   collide, ``m_f v0² / 2 - M v_f² / 2``.
3. The panel, at the velocity ``v_f`` but at its clamped edges, bends and stretches
   plastically until it stops (:func:`stop_panel`).

The third stage takes the motion of a roof, ``w d / a`` (``d`` the distance to the nearest
edge, ``a`` its largest value), that keeps the momentum of the panel in it, ``∫ v_f d dA`` (the
mode approximation of Martin & Symonds 1966), and the work that it takes: the sides and the
hips of the roof are hinges that turn and lengthen together, and the work of each is that of
its layers at the strain of their height, which is the exact interaction of the bending and
the stretching for a section of any layers. With a square yield locus instead it gives back
the closed forms of Qiu, Deshpande & Fleck for discs (:data:`LOCI`). Every outline whose
sides touch one circle (a disc, a square, a regular polygon) responds as the disc.

Strengths: the plastic strength of the faces and, for the core, its crushing stress across the
panel and its strength along the span (:class:`Core`: from a crushing curve and a limit
analysis of its cell, or the estimates of Fleck & Deshpande of common cores); or the plastic
moment and tension of the whole section by
:func:`~morphogen.homogenization.plate_collapse.plate_collapse`.

Not in it: elasticity (the panel stays where it stops: deflections of the order of the
elastic ones are not for it), the tearing of the faces, their wrinkling, what the supports
take of the impulse while the core is still being crushed (thick cores at large impulses:
the ratio of the two durations is given)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

#: The yield loci of a section in tension N and bending M: ``exact``, that of its layers (two
#: thin faces: ``|M|/M0 + |N|/N0 = 1``; a solid plate: ``|M|/M0 + (N/N0)² = 1``);
#: ``circumscribed``, M0 and N0 at once (the smallest deflection), and ``inscribed``, half of
#: each at once (the largest), the bounds of Fleck & Deshpande
LOCI = ("exact", "circumscribed", "inscribed")
#: The models of the crushing of the core: with the inertia of the core (a shock), or its
#: quasi-static crushing stress alone
CRUSHING = ("shock", "static")
#: The cores of :meth:`Core.estimate`
CORES = ("pyramidal", "corrugated", "foam", "hexagonal_honeycomb", "square_honeycomb", "ideal")


def _positive(name: str, value, zero: bool = False) -> float:
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or (out == 0.0 and not zero):
        raise ValueError(f"{name}: {'>= 0' if zero else '> 0'}, got {value!r}")
    return out


# -- the core ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Core:
    """The core of a sandwich panel: its ``density`` (mass per volume of the core), its
    stress of ``crushing`` across the panel (the plateau), its strength ``along`` the span
    (the tension of the core per unit area of its section, 0 if it gives none) and the strain
    of ``densification`` of its crushing."""

    density: float
    crushing: float
    along: float = 0.0
    densification: float = 0.8

    def __post_init__(self) -> None:
        for name in ("density", "crushing"):
            object.__setattr__(self, name, _positive(f"core: {name}", getattr(self, name)))
        object.__setattr__(self, "along", _positive("core: along", self.along, zero=True))
        eps = _positive("core: densification", self.densification)
        if eps >= 1.0:
            raise ValueError(f"core: a densification strain below 1, got {eps:g}")
        object.__setattr__(self, "densification", eps)

    @classmethod
    def estimate(cls, kind: str, relative_density: float, strength: float, density: float,
                 yield_strain: float = 0.002) -> Core:  # fmt: skip
        """The estimates of Fleck & Deshpande (2004) for the common cores (:data:`CORES`) of a
        solid of the yield ``strength``, ``density`` and ``yield_strain`` (its strength over its
        Young's modulus: slender struts and plates buckle before they yield), at a
        ``relative_density``; the densification at ``0.8 - 1.75`` of it."""
        rho, eps = float(relative_density), _positive("yield_strain", yield_strain)
        if not 0.0 < rho < 0.45:
            raise ValueError(f"relative_density: in (0, 0.45), got {relative_density!r}")
        if kind == "pyramidal":  # struts at 45 degrees (the limit at which its two laws meet:
            # the paper prints twice that)
            limit = 48.0 * math.sqrt(2.0) * eps / math.pi**2
            crush = 0.5 * rho if rho > limit else 0.5 * rho * rho / limit
            along = 0.0
        elif kind == "corrugated":  # plates at 45 degrees, or diamond cells, along the span
            limit = 4.0 * math.sqrt(3.0 * eps) / math.pi
            crush = 0.5 * rho if rho > limit else 0.5 * rho * (rho / limit) ** 2
            along = rho
        elif kind == "foam":
            crush = along = 0.3 * rho**1.5
        elif kind == "hexagonal_honeycomb":  # its cells across the panel
            crush, along = rho, 0.0
        elif kind == "square_honeycomb":
            crush, along = rho, 0.5 * rho
        elif kind == "ideal":
            crush = along = rho
        else:
            raise ValueError(f"core: one of {', '.join(CORES)}, got {kind!r}")
        s = _positive("strength", strength)
        return cls(rho * _positive("density", density), crush * s, along * s, 0.8 - 1.75 * rho)

    @classmethod
    def from_curve(cls, strain, stress, density: float, along: float = 0.0) -> Core:
        """The core of a crushing curve (the nominal ``stress`` across the panel against the
        nominal ``strain``, a test or a computation): its densification strain by the maximum
        of the efficiency and the mean stress up to there
        (:func:`~morphogen.homogenization.absorption.energy_absorption`); a curve that does not
        reach the densification ends at its last point."""
        from morphogen.homogenization.absorption import energy_absorption

        x, y = np.asarray(strain, dtype=float), np.asarray(stress, dtype=float)
        found = energy_absorption(x, y).densification_strain
        end = float(x[-1]) if found is None else float(found)
        inside = np.concatenate([x[x < end], [end]])
        values = np.interp(inside, x, y)
        work = float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(inside)))
        return cls(density, work / end, along, min(end, 0.999))

    @classmethod
    def from_cell(cls, image, strength, density, *, size=1.0, across: int | None = None,
                  held: bool = True, densification: float | None = None,
                  refine: int = 1) -> Core:  # fmt: skip
        """The core of a periodic cell, by the limit analysis of its ``image`` of phases (0 its
        pores; a 2D image: a cell extruded out of its plane, in plane strain) in a box of
        ``size``: the strength of its crushing along the axis ``across`` the panel (by default
        the last one), its widening ``held`` by the faces or not, and the mean of its strengths
        in tension along the two axes of the panel (out of the plane of a 2D image: the area
        of its walls times their strength). ``strength`` and ``density``: of the solid, or phase
        -> value; ``densification``: its strain, by default ``0.8 - 1.75`` times the relative
        density (Fleck & Deshpande 2004: that of foams and honeycombs). ``refine``: the
        elements per pixel. It needs Clarabel (:mod:`morphogen.homogenization.limit_analysis`).

        The crushing stress is that of walls that yield in their first shape: walls that buckle
        first, or whose folds touch, call for a curve (:meth:`from_curve`)."""
        from morphogen.homogenization.limit_analysis import LimitAnalysis, LimitCell

        image = np.asarray(image)
        if image.ndim == 3 and 1 in image.shape[2:]:
            image = image[:, :, 0]
        d = image.ndim
        up = d - 1 if across is None else int(across)
        if d not in (2, 3) or not 0 <= up < d:
            raise ValueError("core: a 2D or a 3D image, crushed across along one of its axes")
        phases, counts = np.unique(image, return_counts=True)
        share = dict(zip(phases.tolist(), (counts / image.size).tolist(), strict=True))
        share.pop(0, None)

        def of(values, name):
            table = values if isinstance(values, dict) else dict.fromkeys(share, values)
            missing = [q for q in share if q not in table]
            if missing:
                raise ValueError(f"core: no {name} of the phase {missing[0]}")
            return {q: _positive(f"core: {name}", table[q]) for q in share}

        strengths, densities = of(strength, "strength"), of(density, "density")
        analysis = LimitAnalysis(LimitCell.from_image(image, size, refine=refine),
                                 {0: None, **strengths} if 0 in phases else strengths)  # fmt: skip
        names = ["11", "22", "33"][:d]
        plane = [n for k, n in enumerate(names) if k != up]

        def limit(direction, free=()) -> float:
            with warnings.catch_warnings():  # (a direction that no wall holds: no mechanism)
                warnings.filterwarnings("ignore", message="limit analysis: the .* program ended")
                load = analysis.strength(direction, free=free)
            found = [v for v in (load.lower, load.upper) if math.isfinite(v)]
            if not found:
                raise ValueError(f"core: no limit of the cell in the direction {direction}")
            return float(np.mean(found))

        crush = limit({names[up]: -1.0}, plane if held else ())
        along = [limit({n: 1.0}) for n in plane]
        if d == 2:
            along.append(sum(f * strengths[q] for q, f in share.items()))
        solid = sum(share.values())
        return cls(
            sum(f * densities[q] for q, f in share.items()),
            crush,
            max(float(np.mean(along)), 0.0),
            0.8 - 1.75 * solid if densification is None else densification,
        )


@dataclass(frozen=True)
class CoreCrush:
    """What :func:`crush_core` gives: the nominal compressive ``strain`` of the core, the
    ``time`` that it takes, the ``velocity`` of the panel after it, the ``energy`` lost per unit
    area of the panel, the share of the core that the shock has run through (``crushed``) and
    whether the front face has arrived at the back one with speed to lose (``slapped``: the
    core crushed through)."""

    strain: float
    time: float
    velocity: float
    energy: float
    crushed: float
    slapped: bool


def crush_core(velocity: float, front: float, back: float, core: Core, thickness: float,
               model: str = "shock", points: int = 400) -> CoreCrush:  # fmt: skip
    """The crushing of a ``core`` of the ``thickness`` between a front face of the mass
    ``front`` per unit area, thrown at ``velocity``, and a back face of the mass ``back`` at
    rest, both free.

    ``model`` ``"shock"``: the core ahead of a shock that starts at the front face is at its
    crushing stress and moves with the back face, behind it the core is at the densification
    strain and moves with the front face (Fleck & Deshpande 2004, as Deshpande & Fleck 2000
    and Tan et al. 2005 for cellular solids); ``"static"``: the energy lost is the work of the
    crushing stress. Without mass in the core, both are the same."""
    v0 = _positive("velocity", velocity)
    mf, mb = _positive("front", front), _positive("back", back)
    c = _positive("thickness", thickness)
    if model not in CRUSHING:
        raise ValueError(f"crushing: one of {', '.join(CRUSHING)}, got {model!r}")
    mc = core.density * c
    total = mf + mb + mc
    v = mf * v0 / total
    lost = 0.5 * mf * v0 * (v0 - v)
    eps, sigma = core.densification, core.crushing
    # the pace at which the two faces meet: (v_u - v_d)² against the share x of the core that
    # the shock has run through, from the momentum and the stress ahead of the shock
    #   v_d' = σ / (m_b + ρ (c - X)) ,  X' = (v_u - v_d) / ε ,  v_u = (m_f v0 - m_r v_d) / m_u
    if model == "static":
        strain = lost / (sigma * c)
        if strain > eps:
            strain, crushed, slapped = eps, 1.0, True
        else:
            crushed, slapped = strain / eps, False
        # (the two bodies at the constant stress: the relative speed falls linearly)
        pull = sigma * (1.0 / (mf + 0.5 * mc) + 1.0 / (mb + 0.5 * mc))
        left = max(v0 * v0 - 2.0 * pull * strain * c, 0.0) if slapped else 0.0
        time = (v0 - math.sqrt(left)) / pull
        return CoreCrush(strain, time, v, lost, crushed, slapped)
    n = int(points)
    vd, t, x = 0.0, 0.0, 0.0
    step = 1.0 / n

    def gap(x_, vd_):
        ahead = mb + mc * (1.0 - x_)
        return (mf * v0 - ahead * vd_) / (mf + mc * x_) - vd_

    def rate(x_, vd_):  # d(v_d)/dx, x = X / c, and dt/dx
        g = max(gap(x_, vd_), 1e-9 * v0)
        dt = eps * c / g
        return sigma / (mb + mc * (1.0 - x_)) * dt, dt

    slapped = True
    for _ in range(n):
        k1, t1 = rate(x, vd)
        k2, t2 = rate(x + 0.5 * step, vd + 0.5 * step * k1)
        k3, t3 = rate(x + 0.5 * step, vd + 0.5 * step * k2)
        k4, t4 = rate(x + step, vd + step * k3)
        new = vd + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        if gap(x + step, new) <= 0.0 or gap(x + 0.5 * step, vd + 0.5 * step * k1) <= 0.0:
            # the two meet within this step: the square of the gap falls linearly there
            g = gap(x, vd)
            ahead, behind = mb + mc * (1.0 - x), mf + mc * x
            slope = 2.0 * (sigma * eps * c * (1.0 / ahead + 1.0 / behind) + mc * g * g / behind)
            dx = min(g * g / slope, step)
            x += dx
            t += 2.0 * eps * c * dx / g
            slapped = False
            break
        vd, x = new, x + step
        t += step * (t1 + 2.0 * t2 + 2.0 * t3 + t4) / 6.0
    return CoreCrush(eps * min(x, 1.0), t, v, lost, min(x, 1.0), slapped)


# -- the panel -----------------------------------------------------------------------------

#: The outlines of a panel, and the numbers that give their size
OUTLINES = {"strip": 1, "circle": 1, "rectangle": 2}


@dataclass(frozen=True)
class ClampedPanel:
    """A panel clamped along its whole edge: a sandwich of two ``faces`` (their thicknesses,
    the front one, that takes the blow, first) on a ``core`` of ``core_thickness``, or a solid
    plate (``core`` None, ``faces`` its thickness).

    ``outline``: ``strip`` (long, held along its two sides; ``size`` its half-span),
    ``circle`` (``size`` its radius) or ``rectangle`` (``size`` its two half-sides, or one for a
    square). ``strength``: the plastic strength of the faces, a number, or their flow stress as a
    function of the plastic strain and its rate (a :class:`~morphogen.homogenization.
    flow_stress.FlowStress`, or a callable ``(strain, rate) -> stress``), taken then at the
    strains and the rates of the response; ``density`` their mass per volume. ``moment`` and
    ``tension``: the plastic moment and tension of the whole section per unit width when they
    are known (:func:`~morphogen.homogenization.plate_collapse.plate_collapse`), instead of
    those of the faces and the core."""

    outline: str
    size: float | tuple[float, float]
    faces: float | tuple[float, float]
    strength: object
    density: float
    core: Core | None = None
    core_thickness: float = 0.0
    moment: float | None = None
    tension: float | None = None

    def __post_init__(self) -> None:
        if self.outline not in OUTLINES:
            raise ValueError(f"outline: one of {', '.join(OUTLINES)}, got {self.outline!r}")
        size = tuple(_positive("size", v) for v in np.atleast_1d(self.size))
        if self.outline == "rectangle" and len(size) == 1:
            size = (*size, *size)
        if len(size) != OUTLINES[self.outline]:
            raise ValueError(f"size: {OUTLINES[self.outline]} number(s) for a {self.outline}")
        object.__setattr__(self, "size", size)
        faces = tuple(_positive("faces", v) for v in np.atleast_1d(self.faces))
        if self.core is None:
            if self.core_thickness:
                raise ValueError("core_thickness: of a panel with a core")
            faces = (sum(faces),)
        else:
            if len(faces) == 1:
                faces = (*faces, *faces)
            if len(faces) != 2:
                raise ValueError("faces: the thicknesses of the front face and of the back one")
            object.__setattr__(self, "core_thickness",
                               _positive("core_thickness", self.core_thickness))  # fmt: skip
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "density", _positive("density", self.density))
        if not callable(self._flow()):
            object.__setattr__(self, "strength", _positive("strength", self.strength))
        for name in ("moment", "tension"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _positive(name, getattr(self, name)))
        if (self.moment is None) != (self.tension is None):
            raise ValueError("give the moment and the tension of the section, or neither")

    def _flow(self):
        flow = getattr(self.strength, "yield_stress", self.strength)
        return flow if callable(flow) else None

    def face_strength(self, strain: float = 0.0, rate: float = 0.0) -> float:
        """The strength of the faces averaged up to the plastic ``strain``, at the ``rate``."""
        flow = self._flow()
        if flow is None:
            return float(self.strength)
        x = (np.arange(24) + 0.5) / 24.0 * max(float(strain), 0.0)
        return float(np.mean([float(flow(p, max(float(rate), 1e-12))) for p in x]))

    # -- the outline -----------------------------------------------------------------------

    @property
    def inner_radius(self) -> float:
        """The distance of the middle of the panel to its edge."""
        return min(self.size)

    @property
    def perimeter(self) -> float:
        """The length of the edge (of the two sides of a strip of unit length)."""
        if self.outline == "strip":
            return 2.0
        if self.outline == "circle":
            return 2.0 * math.pi * self.size[0]
        return 4.0 * (self.size[0] + self.size[1])

    @property
    def narrowing(self) -> float:
        """What a line at the distance d of the edge loses of its length per unit of d."""
        return {"strip": 0.0, "circle": 2.0 * math.pi, "rectangle": 8.0}[self.outline]

    @property
    def area(self) -> float:
        a = self.inner_radius
        return self.perimeter * a - 0.5 * self.narrowing * a * a

    # -- the section -----------------------------------------------------------------------

    @property
    def masses(self) -> tuple[float, float, float]:
        """The masses per unit area of the front face, the back one and the core."""
        front = self.faces[0] * self.density
        if self.core is None:
            return front, 0.0, 0.0
        return front, self.faces[1] * self.density, self.core.density * self.core_thickness

    @property
    def areal_mass(self) -> float:
        return sum(self.masses)

    def layers(self, strength: float, core_factor: float = 1.0, crush: float = 0.0):
        """The layers of the section, from the back to the front: rows (height of their lower
        side, of their upper side, strength along the span). The core compressed by ``crush``
        keeps its tension (the area of its walls along the span: Fleck & Deshpande 2004)."""
        if self.core is None:
            return np.array([[0.0, self.faces[0], strength]])
        hf, hb = self.faces
        height = (1.0 - crush) * self.core_thickness
        rows = [[0.0, hb, strength], [hb + height, hb + height + hf, strength]]
        if self.core.along > 0.0:
            along = self.core.along * core_factor / (1.0 - crush)
            rows.insert(1, [hb, hb + height, along])
        return np.array(rows)

    def section(self, strength: float, core_factor: float = 1.0, crush: float = 0.0,
                locus: str = "exact") -> Section:  # fmt: skip
        """The plastic resistance of the section (:class:`Section`), its core compressed by
        ``crush``: that of its layers, or the ``moment`` and the ``tension`` given, the arm of the
        moment reduced with the height of the core."""
        if self.moment is None:
            return Section.of(self.layers(strength, core_factor, crush), locus)
        arm = 1.0
        if self.core is not None:
            h = 0.5 * sum(self.faces)
            arm = ((1.0 - crush) * self.core_thickness + h) / (self.core_thickness + h)
        return Section.given(self.moment * arm, self.tension, locus)


@dataclass(frozen=True)
class Section:
    """The plastic resistance of a section of ``layers`` (:meth:`ClampedPanel.layers`) per unit
    width: its plastic ``moment`` M0 and ``tension`` N0, and the work of a hinge that turns by
    one radian and lengthens by ``e`` (:meth:`work`), by the yield ``locus``. ``loci``: the
    tensions and the moments of the locus, the mean of those of the two senses of bending."""

    moment: float
    tension: float
    loci: np.ndarray
    locus: str = "exact"

    def __post_init__(self) -> None:
        if self.locus not in LOCI:
            raise ValueError(f"locus: one of {', '.join(LOCI)}, got {self.locus!r}")

    @classmethod
    def of(cls, layers, locus: str = "exact", points: int = 400) -> Section:
        """The section of its layers, its locus drawn by the positions of its neutral line."""
        rows = np.asarray(layers, dtype=float).reshape(-1, 3)
        lower, upper, strength = rows.T
        sides = [np.linspace(lo, hi, int(points)) for lo, hi, _ in rows]
        heights = np.unique(np.concatenate(sides))

        def below(z, moment: bool):  # the integral of the strength (times the height) below z
            top = np.clip(z[:, None], lower, upper)
            if moment:
                return 0.5 * ((top**2 - lower**2) * strength).sum(axis=1)
            return ((top - lower) * strength).sum(axis=1)

        n, m = below(heights, False), below(heights, True)
        tension, first = float(n[-1]), float(m[-1])
        # in tension above the neutral line, and below it; the moments about the height 0
        up, down = (tension - 2.0 * n, first - 2.0 * m), (2.0 * n - tension, first - 2.0 * m)
        grid = np.linspace(-tension, tension, 2 * int(points) + 1)
        mean = 0.5 * (np.interp(grid, up[0][::-1], up[1][::-1])
                      + np.interp(grid, down[0], down[1]))  # fmt: skip
        return cls(float(mean[int(points)]), tension, np.column_stack([grid, mean]), locus)

    @classmethod
    def given(cls, moment: float, tension: float, locus: str = "exact") -> Section:
        """A section known by its plastic moment and tension: as two thin faces."""
        m, n = float(moment), float(tension)
        return cls(m, n, np.array([[-n, 0.0], [0.0, m], [n, 0.0]]), locus)

    def work(self, extension) -> np.ndarray:
        """The work of a hinge per unit length and radian at the ``extension`` per radian."""
        e = np.asarray(extension, dtype=float)
        if self.locus == "circumscribed":
            return self.moment + self.tension * e
        if self.locus == "inscribed":
            return 0.5 * (self.moment + self.tension * e)
        n, m = self.loci.T
        return np.max(m + n * e.reshape(-1, 1), axis=1).reshape(e.shape)


@dataclass(frozen=True)
class PanelStop:
    """What :func:`stop_panel` gives: the largest ``deflection``, the ``time`` to reach it and
    the mean plastic strain of the plane of the panel (``stretch``), half the square of the
    slope of the roof."""

    deflection: float
    time: float
    stretch: float


def stop_panel(panel: ClampedPanel, velocity: float, section: Section,
               points: int = 400) -> PanelStop:  # fmt: skip
    """The third stage: the ``panel`` thrown at ``velocity`` and held at its edges, of the
    plastic resistance ``section``, brought to rest in the motion of a roof (see the module).

    A line across the panel, from its edge to the hip or the ridge of the roof at the distance
    d, turns at both by ``w / a`` and lengthens there by ``w d / (2 a)`` per radian: the
    resistance is ``(2 / a) [∫ k D(w d / 2a) dd + l D(w / 2)]``, D the work of a hinge, k the
    hips per unit of d and l the ridge."""
    v, a = _positive("velocity", velocity), panel.inner_radius
    p, k, m = panel.perimeter, panel.narrowing, panel.areal_mass
    ridge = max(p - k * a, 0.0)
    first = 0.5 * p * a * a - k * a**3 / 3.0  # ∫ d dA
    second = p * a**3 / 3.0 - 0.25 * k * a**4  # ∫ d² dA
    energy = 0.5 * m * (v * first) ** 2 / second  # of the roof with the momentum of the panel

    def spent(top: float, n: int):
        """The deflections up to ``top`` and the work spent."""
        w = top * np.linspace(0.0, 1.0, n + 1)
        d = section.work(0.5 * w)
        total = np.concatenate([[0.0], np.cumsum(0.25 * (d[1:] + d[:-1]) * np.diff(w))])  # ∫ D de
        hips = np.full(n + 1, k * a * d[0])
        hips[1:] = k * a * total[1:] / (0.5 * w[1:])
        force = (2.0 / a) * (hips + ridge * d)
        work = np.concatenate([[0.0], np.cumsum(0.5 * (force[1:] + force[:-1]) * np.diff(w))])
        return w, work

    lowest = 2.0 * p * float(section.work(0.0)) / a  # the resistance only grows
    top = energy / lowest
    w, work = spent(top, int(points))
    top = float(np.interp(energy, work, w)) * 1.05
    w, work = spent(top, 4 * int(points))
    deflection = float(np.interp(energy, work, w))
    s = (np.arange(400) + 0.5) / 400.0  # w = deflection (1 - s²)
    left = np.maximum(energy - np.interp(deflection * (1.0 - s * s), w, work), 1e-300)
    speed = a * np.sqrt(2.0 * left / (m * second))
    time = float(np.mean(2.0 * deflection * s / speed))
    return PanelStop(deflection, time, 0.5 * (deflection / a) ** 2)


@dataclass
class PanelResponse:
    """The response of a panel to an impulse (:func:`panel_response`): the ``velocities`` of
    the front face (after the first stage) and of the whole section (after the second), the
    ``core`` stage (None for a solid plate), the deflections of the ``back`` and the ``front``
    faces in the middle, the ``times`` of the last two stages, the mean plastic ``stretch``, the
    plastic ``energy`` by part over the whole panel (a strip: per unit length), the ``strength``
    of the faces and the strain ``rate`` used, and the deflections by the two bounds of the
    yield locus (``bounds``: the smallest, the largest)."""

    panel: ClampedPanel
    impulse: float
    velocities: tuple[float, float]
    core: CoreCrush | None
    back: float
    front: float
    times: tuple[float, float]
    stretch: float
    energy: dict[str, float]
    strength: float
    rate: float
    bounds: tuple[float, float]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """The numbers of the response, in the units given."""
        out = {
            "velocity of the front face": self.velocities[0],
            "velocity of the panel": self.velocities[1],
            "deflection of the back face": self.back,
            "deflection of the front face": self.front,
        }
        out["deflection of the back face, at least"] = self.bounds[0]
        out["deflection of the back face, at most"] = self.bounds[1]
        if self.core is not None:
            out["compression of the core"] = self.core.strain
            out["time of the crushing"] = self.times[0]
        out["time of the bending"] = self.times[1]
        out["mean plastic strain"] = self.stretch
        out["mean strain rate"] = self.rate
        out["strength of the faces"] = self.strength
        out.update({f"energy, {k}": v for k, v in self.energy.items()})
        return out


def panel_response(panel: ClampedPanel, impulse: float, *, centre: float | None = None,
                   crushing: str = "shock", core_rate=None) -> PanelResponse:  # fmt: skip
    """The response of a clamped ``panel`` to an ``impulse`` per unit area (Pa s), taken by its
    front face at once.

    ``centre``: the impulse in the middle, if the blow is not uniform, that crushes the core
    there (``impulse`` is then the uniform one of the same momentum in the motion of the
    panel: :func:`blow_of`). ``crushing``: the model of the core (:func:`crush_core`).
    ``core_rate``: the function ``rate -> factor`` that multiplies the strengths of the core at
    a strain rate (that of a rate-sensitive solid), for its crushing and its stretching.

    Faces whose strength depends on the strain or its rate take it at the mean strain and the
    mean rate of the third stage, found by iterations."""
    blow = _positive("impulse", impulse)
    middle = blow if centre is None else _positive("centre", centre)
    front, back, _ = panel.masses
    total = panel.areal_mass
    v0, vf = blow / front, blow / total
    notes: list[str] = []
    crushed, core = None, panel.core
    if core is not None:
        speed = middle / front
        factor = 1.0 if core_rate is None else float(core_rate(speed / panel.core_thickness))
        hit = replace(core, crushing=core.crushing * factor)
        crushed = crush_core(speed, front, back, hit, panel.core_thickness, crushing)
        if crushed.slapped:
            notes.append("the core is crushed through: the front face slaps the back one, and "
                         "its strains there are not in this model")  # fmt: skip
    squeeze = 0.0 if crushed is None else crushed.strain
    strain, rate = 0.0, 0.0
    for _ in range(40):
        strength = panel.face_strength(strain, rate)
        factor = 1.0 if core_rate is None or rate <= 0.0 else float(core_rate(rate))
        section = panel.section(strength, factor, squeeze)
        stop = stop_panel(panel, vf, section)
        new = (stop.stretch, stop.stretch / stop.time)
        done = abs(new[0] - strain) <= 1e-7 * max(new[0], 1e-30)
        strain, rate = new
        if done or (panel._flow() is None and core_rate is None):
            break
    bounds = [stop_panel(panel, vf, replace(section, locus=name)).deflection
              for name in ("circumscribed", "inscribed")]  # fmt: skip
    # the energies: the crushing, then the stretching and bending shared by the strengths
    kinetic = 0.5 * total * vf * vf * panel.area
    energy: dict[str, float] = {}
    if core is None:
        energy["plate"] = kinetic
    else:
        tensions = [strength * panel.faces[0], strength * panel.faces[1],
                    core.along * factor * panel.core_thickness]  # fmt: skip
        share = [kinetic * t / sum(tensions) for t in tensions]
        lost = 0.5 * front * v0 * (v0 - vf) * panel.area
        energy = {"front face": share[0], "back face": share[1], "core": share[2] + lost}
        if crushed.time > 0.2 * stop.time:
            notes.append(f"the core is crushed in {crushed.time / stop.time:.0%} of the time that "
                         "the panel takes to stop: the stages are not apart, the supports take "
                         "part of the blow meanwhile, and the core is crushed less than "
                         "given")  # fmt: skip
    if stop.stretch > 0.2:
        notes.append(f"a mean plastic strain of {stop.stretch:.0%}: the faces may tear")
    gap = 0.0 if crushed is None else crushed.strain * panel.core_thickness
    return PanelResponse(
        panel, blow, (v0, vf), crushed, stop.deflection, stop.deflection + gap,
        (0.0 if crushed is None else crushed.time, stop.time), stop.stretch, energy, strength,
        rate, (bounds[0], bounds[1]), notes,
    )  # fmt: skip


def blow_of(wave, panel: ClampedPanel, points: int = 60) -> tuple[float, float]:
    """The impulse of a :class:`~morphogen.dynamics.blast.BlastWave` above the middle of a
    ``panel`` (SI units): the uniform one with the same momentum in the motion of the panel,
    ``∫ i d dA / ∫ d dA`` (``d`` the distance to the nearest edge), and that in the middle."""
    n = int(points)
    s = (np.arange(n) + 0.5) / n
    if panel.outline == "strip":
        r = panel.size[0] * s
        weight = panel.size[0] - r
    elif panel.outline == "circle":
        r = panel.size[0] * s
        weight = (panel.size[0] - r) * r
    else:
        x, y = np.meshgrid(panel.size[0] * s, panel.size[1] * s, indexing="ij")
        r = np.hypot(x, y)
        weight = np.minimum(panel.size[0] - x, panel.size[1] - y)
    mean = float(np.sum(wave.impulse_at(r) * weight) / np.sum(weight))
    return mean, float(wave.impulse_at(0.0))


__all__ = [
    "CORES",
    "CRUSHING",
    "LOCI",
    "OUTLINES",
    "ClampedPanel",
    "Core",
    "CoreCrush",
    "PanelResponse",
    "PanelStop",
    "Section",
    "blow_of",
    "crush_core",
    "panel_response",
    "stop_panel",
]
