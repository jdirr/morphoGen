"""Which comes first when a lattice is crushed, yield or buckling, at each temperature and
density.

A lattice of a solid of modulus ``E`` and flow stress ``Y`` under a macroscopic stress along a
direction has three numbers that only its geometry sets (theory notes, §482):

    stiffness   e(ρ):  its modulus over E,
    plastic     p(ρ):  its limit load over Y (a rigid, perfectly plastic solid),
    buckling    b(ρ):  its least buckling stress over E (its small strains before).

It yields first where ``p Y < b E``, and it buckles first elsewhere. Both change with the
density: a wall of thickness ``t`` carries a limit load of order ``t`` and buckles at a stress of
order ``t`` to ``t^3``, so that light lattices buckle; ``E`` and ``Y`` change with the
temperature and the rate, and by far not alike in a polymer: near its glass transition it
loses its flow stress first, then its modulus by a factor of a thousand.

:func:`relative_strengths` computes the three numbers for cells of several densities: meshes of
solid cells (their linear elasticity, :func:`~morphogen.homogenization.cell_buckling.
cell_buckling` and the kinematic limit load of :mod:`~morphogen.homogenization.limit_analysis`)
or frames of struts (:class:`~morphogen.homogenization.frames.SpaceFrame`).
:func:`collapse_map` crosses them with a solid: a thermoplastic law, or its modulus and its
flow stress as functions of the temperature.

**A solid that relaxes.** Under a constant macroscopic rate ``r``, the stress of a lattice of a
linear viscoelastic solid of relaxation modulus ``E(t)`` is ``s(t) = e r ∫_0^t E``. Its modes grow
as fast as the load once ``s(t) = b E(t)``: the solid resists them by what its modulus keeps
after the time of the test. It yields once ``s(t) = p Y``, with ``Y`` the flow stress at the mean
strain rate of the collapse, which the power of the load gives: ``p Y r = ρ Y r_s``, so that
``r_s = r p / ρ``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from morphogen.homogenization.cell_buckling import _stress, cell_buckling, zone_corners
from morphogen.homogenization.elements import voigt_to_tensor
from morphogen.homogenization.frames import SpaceFrame
from morphogen.homogenization.materials import Material
from morphogen.homogenization.thermoplastics import Thermoplastic
from morphogen.mesh.tetra import TetMesh, element_volumes

__all__ = ["CollapseMap", "RelativeStrengths", "collapse_map", "relative_strengths"]

#: The points of the relaxation modulus that a map integrates, and the decades before the time
#: of the test from which they start
_TIMES, _DECADES = 400, 12.0


@dataclass(frozen=True)
class RelativeStrengths:
    """The numbers of a family of lattices under a direction of stress (see the module):
    relative ``density``, ``stiffness`` (the modulus along the load over that of the solid),
    ``plastic`` (the limit load over the flow stress) and ``buckling`` (the buckling stress over
    the modulus), all increasing with the density; ``waves``: the wave vectors of the first
    modes."""

    density: np.ndarray
    stiffness: np.ndarray
    plastic: np.ndarray
    buckling: np.ndarray
    waves: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        arrays = [np.atleast_1d(np.asarray(getattr(self, n), dtype=float))
                  for n in ("density", "stiffness", "plastic", "buckling")]  # fmt: skip
        if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 1:
            raise ValueError("relative strengths: as many values as densities")
        if any(not np.isfinite(a).all() or (a <= 0.0).any() for a in arrays):
            raise ValueError("relative strengths: positive numbers")
        order = np.argsort(arrays[0])
        if (np.diff(arrays[0][order]) <= 0.0).any():
            raise ValueError("relative strengths: distinct densities")
        for name, a in zip(("density", "stiffness", "plastic", "buckling"), arrays, strict=True):
            object.__setattr__(self, name, a[order])
        if self.waves is not None:
            object.__setattr__(self, "waves", np.asarray(self.waves, dtype=float)[order])

    @property
    def critical_strain(self) -> np.ndarray:
        """The macroscopic strain at which an elastic lattice buckles, whatever its solid."""
        return self.buckling / self.stiffness

    def at(self, density) -> RelativeStrengths:
        """The numbers at other densities within the range, by power laws between its points."""
        x = np.atleast_1d(np.asarray(density, dtype=float))
        low, high = self.density[0], self.density[-1]
        if (x < low * (1.0 - 1e-9)).any() or (x > high * (1.0 + 1e-9)).any():
            raise ValueError(f"densities: within those computed, {low:.4g} to {high:.4g}")
        values = [np.exp(np.interp(np.log(x), np.log(self.density), np.log(y)))
                  for y in (self.stiffness, self.plastic, self.buckling)]  # fmt: skip
        return RelativeStrengths(x, *values)

    def exponents(self) -> dict[str, float]:
        """The exponents of the power laws of the density fitted to each number."""
        if len(self.density) < 2:
            raise ValueError("exponents: two densities at least")
        x = np.log(self.density)
        return {name: float(np.polyfit(x, np.log(getattr(self, name)), 1)[0])
                for name in ("stiffness", "plastic", "buckling")}  # fmt: skip


def relative_strengths(cells, stress=None, *, poisson: float = 0.36, asymmetry: float = 1.0,
                       waves=None, tol: float = 1e-7) -> RelativeStrengths:  # fmt: skip
    """The numbers of :class:`RelativeStrengths` of ``cells`` of one family and several
    densities, under the direction of ``stress`` (the macroscopic components by name or six in
    Voigt order; compression along the third axis by default).

    A cell: a mesh of a solid cell (a :class:`~morphogen.mesh.tetra.TetMesh` of one solid, such
    as :func:`~morphogen.mesh.sheets.sheet_mesh` makes) or a
    :class:`~morphogen.homogenization.frames.SpaceFrame` of one material. ``poisson``: the ratio
    of the solid of a mesh; ``asymmetry``: its flow stress in compression over that in tension (1:
    von Mises; above, the criterion of Drucker and Prager, the ``plastic`` number being over the
    flow stress in compression; meshes only). ``waves``: the wave vectors (rows, in units of ``pi``
    over the periods); by default those of the modes of one and of two cells and, for frames,
    long waves too. The limit load of a mesh is its kinematic bound, from above; that of a frame
    the mean of its two bounds. The package Clarabel is needed (``pip install
    morphogen[conic]``)."""
    direction = _stress({"33": -1.0} if stress is None else stress)
    scale = float(np.abs(direction).max())
    direction = direction / scale
    rows, found = [], []
    for cell in cells if isinstance(cells, (list, tuple)) else [cells]:
        if isinstance(cell, TetMesh):
            row, wave = _of_mesh(cell, direction, poisson, asymmetry, waves, tol)
        elif isinstance(cell, SpaceFrame):
            if asymmetry != 1.0:
                raise ValueError("relative_strengths: frames yield alike in tension and "
                                 "compression")  # fmt: skip
            row, wave = _of_frame(cell, direction, waves, tol)
        else:
            raise TypeError("relative_strengths: meshes (TetMesh) or frames (SpaceFrame)")
        rows.append(row)
        found.append(wave)
    return RelativeStrengths(*np.array(rows).T, waves=np.array(found))


def _of_mesh(mesh, direction, poisson, asymmetry, waves, tol):
    from morphogen.homogenization.limit_analysis import (
        DruckerPrager,
        LimitAnalysis,
        LimitCell,
        VonMises,
    )

    phases = np.unique(mesh.phase)
    if len(phases) != 1:
        raise ValueError("relative_strengths: a mesh of one solid, its voids not meshed")
    phase, half = int(phases[0]), np.pi / np.asarray(mesh.size, dtype=float)
    solid = {phase: Material(young=1.0, poisson=poisson)}
    ks = None if waves is None else np.atleast_2d(np.asarray(waves, dtype=float)) * half
    buckled = cell_buckling(mesh, solid, direction, ks, modes=1, order=mesh.order)
    if asymmetry == 1.0:
        criterion = VonMises(1.0)
    else:
        m = 1.0 / float(asymmetry)  # the flow stress in tension over that in compression
        criterion = DruckerPrager(2.0 * m / (np.sqrt(3.0) * (1.0 + m)),
                                  (1.0 - m) / (np.sqrt(3.0) * (1.0 + m)))  # fmt: skip
    analysis = LimitAnalysis(LimitCell.from_mesh(mesh), {phase: criterion}, tol=tol)
    limit = analysis.strength(direction, bounds="kinematic").upper
    density = element_volumes(mesh.nodes, mesh.elements).sum() / np.prod(mesh.size)
    modulus = 1.0 / float(direction @ buckled.strains)
    return (density, modulus, limit, buckled.factor), buckled.wave / half


def _of_frame(frame, direction, waves, tol):
    from morphogen.homogenization.limit_analysis import FrameLimitAnalysis

    young = np.asarray(frame.axial, dtype=float) / np.asarray(frame.area, dtype=float)
    if np.ptp(young) > 1e-9 * young[0]:
        raise ValueError("relative_strengths: a frame of one material")
    young = float(young[0])
    strains = np.linalg.solve(np.asarray(frame.macroscopic_stiffness(), dtype=float), direction)
    half = zone_corners(frame.lattice)[[4, 2, 1]].T  # half the reciprocal vectors (columns)
    if waves is None:
        corners = np.array(list(product((0.0, 1.0), repeat=3)))
        waves = np.concatenate([corners, 0.1 * corners[1:]])
    waves = np.atleast_2d(np.asarray(waves, dtype=float))
    factors = frame.bloch_buckling(voigt_to_tensor(strains, strain=True), waves @ half.T)[:, 0]
    if not np.isfinite(factors).any():
        raise ValueError("relative_strengths: this frame does not buckle under this stress")
    first = int(np.nanargmin(factors))
    limit = FrameLimitAnalysis(frame, 1.0, tol=tol).strength(direction).estimate
    row = (frame.relative_density(), 1.0 / float(direction @ strains) / young, limit,
           float(factors[first]) / young)  # fmt: skip
    return row, waves[first]


@dataclass(frozen=True)
class CollapseMap:
    """What a family of lattices of one solid does first under a compression at a constant
    ``rate``, at each of the ``temperatures`` (rows) and ``densities`` (columns): the stresses at
    which it would yield (``plastic``, ``inf`` for a solid that does not) and buckle
    (``buckling``), and the macroscopic ``strain`` at the first of them."""

    temperatures: np.ndarray
    densities: np.ndarray
    plastic: np.ndarray
    buckling: np.ndarray
    strain: np.ndarray
    rate: float

    @property
    def buckles(self) -> np.ndarray:
        """Whether buckling comes first."""
        return self.buckling < self.plastic

    @property
    def stress(self) -> np.ndarray:
        """The stress at which the first of the two comes."""
        return np.minimum(self.plastic, self.buckling)

    @property
    def rankine(self) -> np.ndarray:
        """An estimate of the strength where both act together, ``1 / (1 / plastic + 1 /
        buckling)`` (Rankine; Merchant 1954): half of either where they are equal."""
        return 1.0 / (1.0 / self.plastic + 1.0 / self.buckling)

    def transition(self) -> np.ndarray:
        """At each temperature, the density below which the lattices buckle and above which they
        yield, by power laws between those of the map: zero where all of them yield, ``inf``
        where all buckle."""
        x = np.log(self.densities)
        out = np.empty(len(self.temperatures))
        for i, (plastic, buckling) in enumerate(zip(self.plastic, self.buckling, strict=True)):
            gap = np.log(buckling) - np.log(plastic)  # negative where it buckles
            last = np.flatnonzero(gap < 0.0)
            if not last.size:
                out[i] = 0.0
            elif last[-1] == len(x) - 1:
                out[i] = np.inf
            else:
                j = last[-1]
                share = gap[j] / (gap[j] - gap[j + 1])
                out[i] = np.exp(x[j] + share * (x[j + 1] - x[j]))
        return out


def collapse_map(strengths: RelativeStrengths, solid, temperatures, *, rate: float = 1e-3,
                 densities=None) -> CollapseMap:  # fmt: skip
    """Cross the numbers of a family of lattices with its solid (see the module).

    ``solid``: a :class:`~morphogen.homogenization.thermoplastics.Thermoplastic` (its relaxation
    and its flow stress at the rate of the collapse), one of its names or its mapping, or
    ``(young, flow)``: the modulus and the flow stress as functions of the temperature, or
    numbers. ``temperatures``: in kelvins for a thermoplastic law; ``rate``: the macroscopic
    strain rate (1/s); ``densities``: within those of ``strengths``, which they are by
    default."""
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    if not (np.isfinite(rate) and rate > 0.0):
        raise ValueError("collapse_map: a positive rate")
    numbers = strengths if densities is None else strengths.at(densities)
    e, p, b = numbers.stiffness, numbers.plastic, numbers.buckling
    shape = (len(temperatures), len(numbers.density))
    plastic, buckling, strain = (np.empty(shape) for _ in range(3))
    if isinstance(solid, (str, dict)):
        solid = Thermoplastic.from_config(solid)
    for i, temperature in enumerate(temperatures):
        if isinstance(solid, Thermoplastic):
            flow = [solid.flow_stress(r, temperature=temperature)
                    for r in rate * p / numbers.density]  # fmt: skip
            plastic[i] = p * np.array(flow)
            buckling[i], curve = _relaxing(solid, temperature, rate, e, b)
            first = np.minimum(plastic[i], buckling[i])
            strain[i] = np.interp(first / e, curve[1], curve[0])
        else:
            young, flow = (float(f(temperature)) if callable(f) else float(f) for f in solid)
            plastic[i], buckling[i] = p * flow, b * young
            strain[i] = np.minimum(plastic[i], buckling[i]) / (e * young)
    return CollapseMap(temperatures, numbers.density, plastic, buckling, strain, float(rate))


def _relaxing(law: Thermoplastic, temperature: float, rate: float, e, b):
    """The buckling stresses of lattices of a solid that relaxes (see the module), and the
    strains and stresses of the solid itself under the rate, from which they come."""
    times = np.geomspace(10.0**-_DECADES, 1.0, _TIMES) / rate
    k, g = law.relaxation(times, temperature)
    modulus = 9.0 * k * g / (3.0 * k + g)
    steps = 0.5 * (modulus[1:] + modulus[:-1]) * np.diff(times)
    stress = rate * np.concatenate([[modulus[0] * times[0]], steps]).cumsum()
    strain = np.minimum(np.interp(b / e, stress / modulus, times * rate), 1.0)
    return e * np.interp(strain, times * rate, stress), (times * rate, stress)
