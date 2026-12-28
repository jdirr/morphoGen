"""The buckling of hierarchical lattices of struts, level by level (theory.md §137).

In a hierarchy of lattices (:mod:`morphogen.models.hierarchy`, each level a lattice of
struts whose struts are made of the lattice of the next level, its axis 3 along them:
the frame ``members``), a strut of one level is a column of the material of the level
below. Each level is a periodic frame of Timoshenko beams (:class:`~morphogen.
homogenization.frames.SpaceFrame`): its struts have the axial modulus ``1 / S33`` and the
shear modulus ``1 / S44`` of the lattice that they are made of (the solid for the last
level) — their bending, their torsion and their transverse shear, soft in a strut made of
a lattice that bends —, and its effective stiffness passes to the level above, from the
smallest level up. The loads go
the other way: the macroscopic stress on the first level makes the axial forces and the
bending moments of its struts; the stress of the most compressed fibre of a strut is the
uniaxial stress on the lattice inside it, along its axis, and so on down. Each level
buckles at a factor of the macroscopic stress: the least of the linear buckling of its
infinite frame under the stress it carries, over the Bloch waves of its cell (the global
buckling of its struts, columns of the material below; by default the waves of the
corners of the Brillouin zone, the modes of two cells along each axis); the structure
buckles at the least of them, the weakest level.

:func:`optimal_levels` takes the solid fractions of the levels of a given total that
maximize the least factor, which most often makes all levels buckle together. For
stretch-dominated lattices the critical stress of an optimal hierarchy of ``n`` levels
scales as ``E ρ^((n+1)/n)`` with its solid fraction ``ρ`` — ``ρ²`` for one level, ``ρ^1.5``
for two —, a structure stable at densities where a lattice of solid struts collapses
(Lakes 1993; Rayneau-Kirkhope, Mao & Farr 2012; theory.md §137).

The struts of the last level may be tubes (a ``wall``): thinner walls on wider tubes
resist the buckling of the struts better for the same solid, until the walls themselves
buckle, locally — the shell buckling of a cylinder under axial compression,
``σ = k E t / (R √(3 (1 − ν²)))`` at the mid-radius ``R`` of a wall of thickness ``t``
(``k`` the knockdown of real shells, 1 the classical value). :func:`optimal_levels` then
takes the ratio of the wall to the radius as a free parameter too, and the critical
stress of an optimal hierarchy of ``n`` levels of tubes scales as ``E ρ^((n+2)/(n+1))``:
the tubes are worth a level (Rayneau-Kirkhope, Mao & Farr 2012).

References: R. Lakes, Nature 361 (1993) 511; D. Rayneau-Kirkhope, Y. Mao, R. Farr, Phys.
Rev. Lett. 109 (2012) 204301; R. S. Farr, Y. Mao, EPL 84 (2008) 14001; G. R. Cowper,
J. Appl. Mech. 33 (1966) 335; S. P. Timoshenko, J. M. Gere, Theory of Elastic Stability
(1961).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np

from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.frames import SPACE_LATTICES, SpaceFrame
from morphogen.settings import without_blas_threads

#: The uniaxial compression along the axis 3 of a cell (the axis of the strut it fills)
COMPRESSION = -np.outer(np.eye(3)[2], np.eye(3)[2])


def _voigt(stress) -> np.ndarray:
    s = np.asarray(stress, dtype=float)
    if s.shape == (6,):
        return s
    if s.shape != (3, 3):
        raise ValueError("stress: a 3 x 3 tensor or its six components (11, 22, 33, 23, 31, 12)")
    return np.array([s[a, b] for a, b in VOIGT])


def _strain(stiffness: np.ndarray, stress) -> np.ndarray:
    """The macroscopic strain tensor of a stress under a stiffness (Voigt, engineering
    shear strains)."""
    e = np.linalg.solve(stiffness, _voigt(stress))
    out = np.zeros((3, 3))
    for k, (a, b) in enumerate(VOIGT):
        value = e[k] if a == b else 0.5 * e[k]
        out[a, b] = out[b, a] = value
    return out


def _fibres(frame: SpaceFrame, strain: np.ndarray, bending: bool = True) -> tuple[float, float]:
    """The stresses of the most compressed and of the most stretched fibres of the beams
    under a macroscopic strain, both positive (zero when none): ``∓N / A + |M| r / I``,
    ``M`` the larger of the bending moments at the ends of a beam (``bending`` False:
    ``∓N / A``, the mean stress of its section)."""
    _, w = frame.axial_forces(strain)
    young = frame.axial / frame.area
    inertia = frame.bending / young
    radius = np.sqrt(frame.polar + frame.area / (2.0 * np.pi))  # (the outer, disc or tube)
    compressed = stretched = 0.0
    for k, ((km, _), d, idx) in enumerate(
        zip(frame._matrices(), frame.vectors(), frame._dofs(), strict=True)
    ):
        u = np.zeros(12)
        u[6:9] = strain @ d
        f = km @ (u + w[idx])
        e = d / np.linalg.norm(d)
        moment = max(np.linalg.norm(m - (m @ e) * e) for m in (f[3:6], f[9:12]))
        axial = float(f[6:9] @ e) / frame.area[k]
        bent = moment * radius[k] / inertia[k] if bending else 0.0
        compressed = max(compressed, -axial + bent)
        stretched = max(stretched, axial + bent)
    return compressed, stretched


def tube_kappa(ratio: float) -> float:
    """Cowper's shear coefficient of a tube whose bore is ``ratio`` of its outer radius,
    at ``ν = 0``: ``6 (1 + m²)² / (7 (1 + m²)² + 20 m²)`` — 6/7 for a disc, 1/2 for a thin
    tube (Cowper 1966)."""
    m2 = float(ratio) ** 2
    return 6.0 * (1.0 + m2) ** 2 / (7.0 * (1.0 + m2) ** 2 + 20.0 * m2)


def lattice_frame(kind: str, radius: float, young: float, shear: float, *,
                  elements: int = 4, kappa: float | None = 6.0 / 7.0,
                  wall: float | None = None) -> SpaceFrame:  # fmt: skip
    """The frame of the cubic cell of edge 1 of a lattice of struts of ``radius``
    (relative to the cell), of axial modulus ``young`` and shear modulus ``shear`` (their
    torsion and, with a shear coefficient ``kappa``, their transverse shear ``κGA``:
    Timoshenko beams; None: Euler–Bernoulli beams), each strut cut into ``elements``
    beams. With a ``wall`` (thinner than the radius), tubes: their area ``π (R² − r²)``,
    their inertia ``π (R⁴ − r⁴) / 4`` and the shear coefficient of :func:`tube_kappa`
    for the ``kappa`` of discs, 6/7."""
    frame = SpaceFrame.lattice_of(kind, radius=radius, young=young, elements=elements)
    if wall is not None and wall < radius:
        bore = radius - float(wall)
        area = np.full(len(frame.beams), np.pi * (radius**2 - bore**2))
        inertia = np.full(len(frame.beams), np.pi * (radius**4 - bore**4) / 4.0)
        polar = np.full(len(frame.beams), (radius**2 + bore**2) / 2.0)
        if kappa is not None and abs(kappa - 6.0 / 7.0) < 1e-12:
            kappa = tube_kappa(bore / radius)
        frame = replace(frame, area=area, axial=young * area, bending=young * inertia,
                        polar=polar)  # fmt: skip
    inertia = frame.bending / young
    transverse = None if kappa is None else kappa * shear * frame.area
    return replace(frame, torsion=shear * 2.0 * inertia, shear=transverse)


def shell_buckling(young: float, poisson: float, radius: float, wall: float,
                   knockdown: float = 1.0) -> float:  # fmt: skip
    """The stress at which the wall of a tube buckles locally under axial compression:
    ``k E t / (R √(3 (1 − ν²)))``, ``R`` the radius of the middle of the wall of thickness
    ``t`` (the outer ``radius`` less half the ``wall``), ``k`` the ``knockdown`` of real
    shells (1: the classical value of Lorenz, Timoshenko and Southwell)."""
    middle = float(radius) - 0.5 * float(wall)
    return (float(knockdown) * float(young) * float(wall)
            / (middle * math.sqrt(3.0 * (1.0 - float(poisson) ** 2))))  # fmt: skip


def corner_waves(frame: SpaceFrame, sampling: int = 2) -> np.ndarray:
    """The wave vectors ``(n / sampling) b`` of the reciprocal vectors ``b`` of the cell of
    a frame, ``n`` in ``range(sampling)³``: its periodic modes over ``sampling`` cells
    along each axis (2: the centre and the corners of the Brillouin zone)."""
    m = int(sampling)
    if m < 1:
        raise ValueError("sampling: a positive number of waves along each axis")
    steps = np.array(list(product(range(m), repeat=3)), dtype=float) / m
    return steps @ frame.reciprocal().T


def frame_buckling(frame: SpaceFrame, strain, sampling: int = 2) -> float:
    """The least positive factor of the linear buckling of an infinite periodic frame
    under ``λ strain``, over the Bloch waves of :func:`corner_waves` (inf when none)."""
    if int(sampling) == 1:
        loads, _ = frame.buckling(strain, modes=1)
        return float(loads[0]) if len(loads) else math.inf
    found = frame.bloch_buckling(strain, corner_waves(frame, sampling), modes=1)
    found = found[np.isfinite(found)]
    return float(found.min()) if found.size else math.inf


@dataclass
class LevelBuckling:
    """The buckling of one level of a hierarchy of lattices (:func:`level_buckling`): its
    ``level`` (0 the first), the ``kind`` of its lattice and the ``radius`` of its struts
    (relative to its cell), its ``relative_density`` (the struts' volume over the cell's,
    overlaps at the nodes counted), the axial ``modulus`` and the ``shear`` modulus of its
    struts (those of the level below, or of the solid), its effective ``stiffness`` (6 x
    6, Voigt, in the axes of its cell), the ``load`` on its cell per unit macroscopic
    stress (3 x 3: the macroscopic stress for the first level, the largest compression
    along its axis for the others) and ``tension``, the largest tension along its axis
    (the others), the ``factor`` of the macroscopic stress at which its struts buckle
    (inf when none is compressed), and ``fibre`` and ``fibre_tension``, the stresses of
    the most compressed and of the most stretched fibres of its struts per unit
    macroscopic stress (the compression and the tension of the level below); ``wall``,
    that of its struts if they are tubes (relative to its cell; None: solid)."""

    level: int
    kind: str
    radius: float
    relative_density: float
    modulus: float
    shear: float
    stiffness: np.ndarray = field(repr=False)
    load: np.ndarray = field(repr=False)
    tension: float = 0.0
    factor: float = math.inf
    fibre: float = 0.0
    fibre_tension: float = 0.0
    wall: float | None = None

    @property
    def axial_modulus(self) -> float:
        """The modulus of the lattice along its axis 3: that of a strut of the level above
        made of it."""
        return float(1.0 / np.linalg.inv(self.stiffness)[2, 2])


@dataclass
class HierarchyBuckling:
    """The buckling of a hierarchy of lattices level by level (:func:`level_buckling`):
    its ``levels`` (:class:`LevelBuckling`, the first first), the macroscopic ``stress``
    that the factors multiply, the ``yield_stress`` of the solid of its last level (None:
    elastic) and, for tubes, the stress at which their walls buckle locally,
    ``shell_stress`` (:func:`shell_buckling`)."""

    levels: list
    stress: np.ndarray = field(repr=False)
    yield_stress: float | None = None
    shell_stress: float | None = None

    @property
    def shell_factor(self) -> float:
        """The factor of the macroscopic stress at which the walls of the tubes of the last
        level buckle locally, under their most compressed fibre (inf for solid struts)."""
        last = self.levels[-1]
        if self.shell_stress is None or last.fibre <= 0.0:
            return math.inf
        return float(self.shell_stress) / last.fibre

    @property
    def buckling(self) -> float:
        """The least factor of the buckling of the levels."""
        return min(level.factor for level in self.levels)

    @property
    def yield_factor(self) -> float:
        """The factor of the macroscopic stress at which the most stressed fibre of the
        solid struts of the last level yields (inf without a yield stress)."""
        last = self.levels[-1]
        extreme = max(last.fibre, last.fibre_tension)
        if self.yield_stress is None or extreme <= 0.0:
            return math.inf
        return float(self.yield_stress) / extreme

    @property
    def factor(self) -> float:
        """The structure fails at this multiple of the macroscopic stress: the least of the
        buckling of its levels, of the yield of its solid and of the local buckling of the
        walls of its tubes."""
        return min(self.buckling, self.yield_factor, self.shell_factor)

    @property
    def governs(self) -> str:
        """What fails first: ``"yield"``, ``"local buckling of the tubes"`` or ``"buckling
        of level k"``."""
        if self.yield_factor < min(self.buckling, self.shell_factor):
            return "yield"
        if self.shell_factor < self.buckling:
            return "local buckling of the tubes"
        return f"buckling of level {self.weakest}"

    @property
    def weakest(self) -> int:
        """The level that buckles first."""
        return int(np.argmin([level.factor for level in self.levels]))

    @property
    def relative_density(self) -> float:
        """The solid fraction of the structure: the product of those of its levels."""
        return float(np.prod([level.relative_density for level in self.levels]))

    @property
    def stiffness(self) -> np.ndarray:
        """The effective stiffness of the structure (that of its first level)."""
        return self.levels[0].stiffness

    def entries(self) -> dict[str, float]:
        out = {"factor": self.factor, "buckling": self.buckling,
               "weakest": float(self.weakest),
               "relative_density": self.relative_density}  # fmt: skip
        if self.yield_stress is not None:
            out["yield_factor"] = self.yield_factor
        if self.shell_stress is not None:
            out["shell_factor"] = self.shell_factor
            out["wall"] = float(self.levels[-1].wall)
        for level in self.levels:
            k = level.level
            out[f"factor_{k}"] = level.factor
            out[f"relative_density_{k}"] = level.relative_density
            out[f"modulus_{k}"] = level.modulus
        return out


def _levels_of(lattices) -> list[tuple[str, float, float | None]]:
    """``(kind, radius, wall)`` of each level: pairs ``(kind, radius)``, triples with the
    ``wall`` of tubes (the last level only; None: solid struts), mappings ``{kind, radius,
    wall}``, or a model ``hierarchy`` (or its realization) whose levels are all lattices
    of struts."""
    model = lattices if hasattr(lattices, "models") else getattr(lattices, "model", None)
    if model is not None and hasattr(model, "models"):
        return [(*item, None)[:3] for item in lattice_levels(model)]
    out = []
    for item in lattices:
        if isinstance(item, dict):
            kind, radius, wall = item.get("kind"), item.get("radius"), item.get("wall")
        else:
            kind, radius, wall = (*item, None)[:3]
        if kind not in SPACE_LATTICES:
            raise ValueError(f"lattices: one of {sorted(SPACE_LATTICES)}, got {kind!r}")
        if not (radius is not None and 0.0 < float(radius) < 0.5):
            raise ValueError("lattices: the radius of the struts, relative to the cell")
        if wall is not None and not 0.0 < float(wall) <= float(radius):
            raise ValueError("lattices: the wall of tubes, in (0, radius] (radius: solid)")
        if wall is not None and float(wall) >= float(radius):
            wall = None  # (a wall of the whole radius: solid)
        out.append((str(kind), float(radius), None if wall is None else float(wall)))
    if not out:
        raise ValueError("lattices: at least one level")
    if any(wall is not None for _, _, wall in out[:-1]):
        raise ValueError("lattices: tubes at the last level only (the struts of the others "
                         "are made of the lattice of the next)")  # fmt: skip
    return out


def lattice_levels(hierarchy) -> list[tuple]:
    """The ``(kind, radius)`` of each level of a model ``hierarchy`` (or of its
    realization) whose levels are all lattices of struts (``strut_lattice``), the frame of
    every level but the first ``members`` (the axis 3 of its cell along the struts that it
    fills), the radius relative to the cell of the level; ``(kind, radius, wall)`` for
    the last if its struts are tubes (``wall_thickness``; the others solid)."""
    model = hierarchy if hasattr(hierarchy, "models") else getattr(hierarchy, "model", None)
    if model is None or not hasattr(model, "models"):
        raise ValueError("lattice_levels: a model 'hierarchy' (or its realization)")
    below = model.levels()
    subs = [model.models[0], *(sub for sub, _ in below)]
    out = []
    for k, sub in enumerate(subs):
        if getattr(sub, "name", None) != "strut_lattice":
            raise ValueError(f"level {k}: the buckling of the levels takes lattices of "
                             "struts (strut_lattice)")  # fmt: skip
        if getattr(sub, "wall_thickness", None) and k < len(subs) - 1:
            raise ValueError(f"level {k}: solid struts (no wall_thickness): tubes at the "
                             "last level only")  # fmt: skip
        if sub.cell not in SPACE_LATTICES or not sub.spec.plain:
            raise ValueError(f"level {k}: one of the frames {sorted(SPACE_LATTICES)} (neither "
                             "reinforced nor curved)")  # fmt: skip
        if k > 0 and below[k - 1][1].frame != "members":
            raise ValueError(f"level {k}: its cell along the struts above (frame 'members')")
        edges = set(np.ravel(getattr(sub, "cell_size", None) or 1.0).tolist())
        if len(edges) > 1:
            raise ValueError(f"level {k}: a cubic cell (one cell_size), not three edges")
        size = float(edges.pop())
        law = sub.strut_radius
        wall = float(getattr(sub, "wall_thickness", None) or 0.0) / size
        if law is None or sub.volume_fraction is not None:  # the radius of its fraction
            from morphogen.models.lattice import strut_radius

            if sub.volume_fraction is None:
                raise ValueError(f"level {k}: struts of one radius")
            radius = float(strut_radius(sub.cell, float(sub.volume_fraction), wall))
        else:
            if not law.is_constant:
                raise ValueError(f"level {k}: struts of one radius, not a distribution")
            radius = float(law.mean()) / size
        out.append((sub.cell, radius, wall) if 0.0 < wall < radius else (sub.cell, radius))
    return out


@without_blas_threads  # (the small dense problems of frames, many of them)
def level_buckling(lattices, young: float, poisson: float, stress=None, *,
                   elements: int = 4, sampling: int = 2, bending: bool = True,
                   timoshenko: bool = True, yield_stress: float | None = None,
                   knockdown: float = 1.0) -> HierarchyBuckling:  # fmt: skip
    """The buckling of a hierarchy of lattices of struts under a macroscopic ``stress``
    (3 x 3 or Voigt; uniaxial compression along z by default), level by level.

    ``lattices``: the ``(kind, radius)`` of each level from the first (the kinds of
    :data:`~morphogen.homogenization.frames.SPACE_LATTICES`, the radius of the struts
    relative to the cell of the level; ``(kind, radius, wall)`` for tubes at the last
    level), or a model ``hierarchy`` of lattices of struts (:func:`lattice_levels`); the
    struts of the last level are of the solid (``young``, ``poisson``), those of each
    other level of the lattice of the next, its axis 3 along them. ``elements``: the
    beams of each strut; ``sampling``: the Bloch waves of :func:`corner_waves` over which
    the buckling of each level is the least (1: the periodic modes of one cell alone);
    ``bending``: the load of the lattice inside a
    strut is the stress of its most compressed fibre, the bending moments of its ends
    with its axial force (False: its axial stress alone); ``timoshenko``: the transverse
    shear of the struts (``κ = 6/7``, Cowper's for a circle at ``ν = 0``; False:
    Euler–Bernoulli beams); ``yield_stress``: that of the solid, whose struts yield where
    their most stressed fibre reaches it. A strut in tension stretches the lattice inside
    it, whose transverse struts may be compressed: each level below the first buckles at
    the least of its factors under the largest compression and under the largest tension
    that the struts above put on it. The walls of tubes buckle locally at
    :func:`shell_buckling` (``knockdown``: its factor for real shells, 1 the classical
    value), under the most compressed fibre of the last level. :class:`HierarchyBuckling`."""
    specs = _levels_of(lattices)
    load = COMPRESSION if stress is None else np.asarray(stress, dtype=float)
    load = load if load.shape == (3, 3) else _tensor(load)
    kappa = 6.0 / 7.0 if timoshenko else None
    modulus, shear = float(young), float(young) / (2.0 * (1.0 + float(poisson)))
    frames, moduli = [], []
    for kind, radius, wall in reversed(specs):  # the stiffness, from the smallest level up
        frame = lattice_frame(kind, radius, modulus, shear, elements=elements, kappa=kappa,
                              wall=wall)  # fmt: skip
        frames.append(frame)
        moduli.append((modulus, shear))
        compliance = np.linalg.inv(frame.macroscopic_stiffness())
        modulus, shear = 1.0 / compliance[2, 2], 1.0 / compliance[3, 3]
    frames, moduli = frames[::-1], moduli[::-1]
    levels = []
    pressed = pulled = 0.0  # the compression and the tension on a cell, per unit macro stress
    for k, ((kind, radius, wall), frame) in enumerate(zip(specs, frames, strict=True)):
        stiffness = frame.macroscopic_stiffness()
        if k == 0:
            strain = _strain(stiffness, load)
            factor = frame_buckling(frame, strain, sampling)
            compressed, stretched = _fibres(frame, strain, bending)
            on, tension = load, 0.0
        else:  # (per unit compression along the axis of the cell)
            strain = _strain(stiffness, COMPRESSION)
            factor = math.inf
            if pressed > 0.0:
                factor = frame_buckling(frame, strain, sampling) / pressed
            if pulled > 0.0:
                factor = min(factor, frame_buckling(frame, -strain, sampling) / pulled)
            a, b = _fibres(frame, strain, bending)
            compressed, stretched = max(pressed * a, pulled * b), max(pressed * b, pulled * a)
            on, tension = pressed * COMPRESSION, pulled
        levels.append(LevelBuckling(k, kind, radius, frame.relative_density(), *moduli[k],
                                    stiffness, on, tension, factor, compressed, stretched,
                                    wall))  # fmt: skip
        pressed, pulled = compressed, stretched
    kind, radius, wall = specs[-1]
    shell = None
    if wall is not None:
        shell = shell_buckling(young, poisson, radius, wall, knockdown)
    return HierarchyBuckling(levels, load, None if yield_stress is None else float(yield_stress),
                             shell)  # fmt: skip


def _tensor(voigt) -> np.ndarray:
    v = np.asarray(voigt, dtype=float)
    out = np.zeros((3, 3))
    for k, (a, b) in enumerate(VOIGT):
        out[a, b] = out[b, a] = v[k]
    return out


@without_blas_threads
def optimal_levels(kinds, density: float, young: float, poisson: float, stress=None, *,
                   elements: int = 4, sampling: int = 2, bending: bool = True,
                   timoshenko: bool = True, yield_stress: float | None = None,
                   largest: float = 0.5, tubes: bool = False, knockdown: float = 1.0,
                   thinnest: float = 1e-3) -> HierarchyBuckling:  # fmt: skip
    """The hierarchy of lattices of the ``kinds`` (one per level, the first first) and of
    solid fraction ``density`` that fails at the largest factor of the macroscopic
    ``stress``: the solid fractions of its levels (at most ``largest`` each; the radii of
    their struts) that maximize the least factor of the buckling of its levels and of the
    yield of its solid (with a ``yield_stress``) — bounded search over the logarithm of
    the first for two levels, the simplex of Nelder and Mead beyond. ``tubes``: the struts
    of the last level are tubes, the ratio of their wall to their radius (at least
    ``thinnest``) free too, against the local buckling of their walls (``knockdown``).
    :class:`HierarchyBuckling` of that hierarchy (the other options those of
    :func:`level_buckling`)."""
    from scipy.optimize import minimize, minimize_scalar

    kinds = [str(k) for k in kinds]
    if not 0.0 < density < 1.0:
        raise ValueError("optimal_levels: a solid fraction in (0, 1)")
    if not density < largest <= 1.0:
        raise ValueError("optimal_levels: the largest fraction of a level, above the density")
    if density > largest ** len(kinds):
        raise ValueError(f"optimal_levels: {len(kinds)} levels of at most {largest} make at "
                         f"most {largest ** len(kinds):.3g} of solid")  # fmt: skip
    unit = {kind: lattice_frame(kind, 1.0, 1.0, 0.5, elements=1).relative_density()
            for kind in set(kinds)}  # (the relative density of struts of radius 1)  # fmt: skip
    n, total, top = len(kinds), math.log(density), math.log(largest)
    options = {"elements": elements, "sampling": sampling, "bending": bending,
               "timoshenko": timoshenko, "yield_stress": yield_stress,
               "knockdown": knockdown}  # fmt: skip
    thin = math.log(float(thinnest))
    if tubes and not 0.0 < float(thinnest) < 1.0:
        raise ValueError("optimal_levels: the thinnest wall, a ratio to the radius in (0, 1)")

    def specs(free):
        """The levels of the free variables: the logarithms of the fractions of all
        levels but the last, then (tubes) that of the ratio of the wall to the radius."""
        free = np.atleast_1d(np.asarray(free, dtype=float))
        ratio = math.exp(min(0.0, float(free[-1]))) if tubes else 1.0
        fractions = free[:-1] if tubes else free
        x = [*fractions, total - float(np.sum(fractions))]
        out = []
        for v, kind in zip(x, kinds, strict=True):
            out.append([kind, math.sqrt(math.exp(v) / unit[kind]), None])
        if tubes:  # (the area of tubes of the fraction: π R² (1 − (1 − w)²))
            out[-1][1] /= math.sqrt(1.0 - (1.0 - ratio) ** 2)
            out[-1][2] = ratio * out[-1][1] if ratio < 1.0 else None
        return x, [tuple(item) for item in out]

    def solve(free):
        return level_buckling(specs(free)[1], young, poisson, stress, **options)

    def objective(free):
        x, levels = specs(free)
        excess = sum(max(0.0, v - top) for v in x)
        if tubes:
            excess += max(0.0, thin - float(np.atleast_1d(free)[-1]))
        if excess > 0.0:  # (a level beyond the largest fraction, a wall below the thinnest)
            return 1e3 * (1.0 + excess)
        if max(radius for _, radius, _ in levels) >= 0.45:  # (tubes too wide for their cell)
            return 1e3
        factor = solve(free).factor
        return -math.log(factor) if 0.0 < factor < math.inf else 1e3

    free_count = n - 1 + (1 if tubes else 0)
    if free_count == 0:
        return solve(np.zeros(0))
    if free_count == 1:
        if tubes:  # (one level of tubes: the ratio of their walls alone)
            bounds = (thin, 0.0)
        else:
            lower = total - top * (n - 1)  # (the others at the largest fraction)
            bounds = (max(lower, total - top), top)
        best = minimize_scalar(objective, bounds=bounds, method="bounded",
                               options={"xatol": 1e-4})  # fmt: skip
        return solve(np.atleast_1d(best.x))
    start = np.full(n - 1, total / n)
    if tubes:
        start = np.append(start, 0.5 * thin)
    settings = {"xatol": 1e-4, "fatol": 1e-7, "maxiter": 300 * free_count}
    best = minimize(objective, start, method="Nelder-Mead", options=settings)
    return solve(best.x)
