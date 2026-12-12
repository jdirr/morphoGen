"""Filament-wound pressure vessels: the netting analysis of their cylinder, their geodesic
isotensoid domes, and their design.

**Netting.** The fibres alone carry the loads (the matrix is left out). A cylinder of radius
``R`` under the internal pressure ``p`` carries ``N_x = p R / 2`` along its axis and
``N_y = p R`` around it. Helical layers wound at ``±alpha`` from the axis, of thickness
``h_h``, and hoop layers of thickness ``h_c``, their fibres at the stress ``sigma``, carry
``N_x = sigma h_h cos^2 alpha`` and ``N_y = sigma (h_h sin^2 alpha + h_c)``:

    ``h_h = p R / (2 sigma cos^2 alpha)``,  ``h_c = p R (2 - tan^2 alpha) / (2 sigma)``,

the hoop layers vanishing at ``tan^2 alpha = 2`` (``alpha = 54.74°``, the angle of a vessel
wound helically alone).

**Geodesic isotensoid domes.** A fibre wound on a shell of revolution without slipping
follows a geodesic, whose angle to the meridian obeys Clairaut's relation ``r sin alpha =
r0`` (``r0`` the radius of the polar opening, where the fibres turn round). The number of
fibres crossing a parallel is conserved, so that the thickness of the helical layer is
``h(r) = h_h cos(alpha_c) R / (r cos alpha)``. The netting shell carries ``N_phi = sigma h
cos^2 alpha`` along its meridians and ``N_theta = sigma h sin^2 alpha`` around them, and an
isotensoid dome keeps ``sigma`` the same everywhere. A pressure on the polar boss being
carried by the boss (the netting shell has no meridional resultant at the opening, its
fibres turning round there), the equilibrium of the part of the dome beyond a parallel,
``2 pi r N_phi sin(psi) = pi p (r^2 - r0^2)`` (``psi`` the angle of the normal to the
axis), gives, with ``rho = r / R`` and ``rho0 = r0 / R``,

    ``sin(psi) = rho sqrt(rho^2 - rho0^2) / sqrt(1 - rho0^2)``,  ``dz / dr = -tan(psi)``

(Vasiliev 2009): the meridian, vertical at the cylinder and flat at the polar opening, is
convex all along, Laplace's equation ``N_phi / R1 + N_theta / R2 = p`` giving ``R2 / R1 =
(2 r^2 - r0^2) / (r^2 - r0^2)`` (``R1`` the radius of curvature of the meridian, ``R2 = r /
sin psi``). Were the pressure on the boss carried by the shell, the equilibrium would give
``R2 / R1 = 2 - tan^2 alpha``, an inflexion where ``tan alpha = sqrt(2)``, and a meridian
turning vertical again before the opening. Without an opening its height is ``R B(3/4,
1/2) / 4 = 0.599 R``.

:class:`IsotensoidVessel` designs a vessel of a cylinder and two such domes: the angle of its
helical layers (geodesic on the cylinder, ``sin alpha = r0 / R``), the thicknesses of
netting at its burst pressure and their plies, its volume and the mass of its composite,
and the burst of its cylinder by the failure of its plies (:mod:`morphogen.laminates.clt`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.integrate import quad

from morphogen.laminates.clt import Laminate, Layer
from morphogen.laminates.plies import Ply

#: The angle of a cylinder wound helically alone (tan^2 alpha = 2)
NETTING_ANGLE = math.degrees(math.atan(math.sqrt(2.0)))


def netting_cylinder(pressure: float, radius: float, angle: float, strength: float,
                     hoop_strength: float | None = None) -> dict[str, float]:  # fmt: skip
    """The netting thicknesses of a cylinder (see the module): ``helical`` (both ``±angle``
    layers, degrees from the axis) and ``hoop``, of fibres at the stresses ``strength``
    and ``hoop_strength`` (the same by default; per unit thickness of the layers), and the
    resultants ``Nx`` and ``Ny``. The hoop thickness is negative beyond 54.74°, where the
    helical layers alone carry more than the hoop load."""
    p, r = float(pressure), float(radius)
    a = math.radians(float(angle))
    s = float(strength)
    sc = s if hoop_strength is None else float(hoop_strength)
    helical = p * r / (2.0 * s * math.cos(a) ** 2)
    hoop = p * r * (2.0 - math.tan(a) ** 2) / (2.0 * sc) if hoop_strength is None else (
        p * r - s * helical * math.sin(a) ** 2) / sc  # fmt: skip
    return {"helical": helical, "hoop": hoop, "Nx": p * r / 2.0, "Ny": p * r}


@dataclass(frozen=True)
class Dome:
    """A geodesic isotensoid dome of the cylinder ``radius`` and the polar opening
    ``polar_radius``: its meridian (``r``, ``z``, the height above the end of the
    cylinder), the angle of its fibres ``alpha`` (degrees from the meridian), the angle
    ``psi`` of its normal to the axis, the thickness of its helical layer over that on the
    cylinder (``thickness``) and its ``height``."""

    radius: float
    polar_radius: float
    r: np.ndarray
    z: np.ndarray
    alpha: np.ndarray
    psi: np.ndarray
    thickness: np.ndarray
    height: float

    def volume(self) -> float:
        """The volume within the dome (above the end of the cylinder)."""
        r0, big_r = self.polar_radius, self.radius
        return math.pi * big_r**3 * _integral(lambda rho: rho * rho, r0 / big_r)

    def area(self) -> float:
        """The area of its surface (from the polar opening to the cylinder)."""
        r0, big_r = self.polar_radius, self.radius
        return 2.0 * math.pi * big_r**2 * _integral_ds(lambda rho: rho, r0 / big_r)

    def helical_volume(self, thickness: float) -> float:
        """The volume of its helical layer, ``thickness`` on the cylinder (its fibres
        conserved: thicker towards the opening, see the module)."""
        r0, big_r = self.polar_radius, self.radius
        rho0 = r0 / big_r
        c = math.sqrt(1.0 - rho0 * rho0)
        return 2.0 * math.pi * big_r**2 * thickness * _integral_ds(
            lambda rho: rho * c / math.sqrt(rho * rho - rho0 * rho0), rho0)  # fmt: skip


def _sin_psi(rho: float, rho0: float) -> float:
    return rho * math.sqrt(max(rho * rho - rho0 * rho0, 0.0)) / math.sqrt(1.0 - rho0 * rho0)


def _integral(weight, rho0: float, upper: float = 1.0) -> float:
    """``int_{rho}^{upper} weight(rho) tan(psi) d rho`` from ``rho0``, the singularity of
    ``tan psi`` at 1 removed by ``rho = 1 - u^2``."""

    def f(u):
        rho = 1.0 - u * u
        s = _sin_psi(rho, rho0)
        return weight(rho) * s / math.sqrt(max(1.0 - s * s, 1e-300)) * 2.0 * u

    lo = math.sqrt(max(1.0 - upper, 0.0))
    return quad(f, lo, math.sqrt(1.0 - rho0), limit=400, epsabs=0.0, epsrel=1e-10)[0]


def _integral_ds(weight, rho0: float) -> float:
    """``int_{rho0}^1 weight(rho) d rho / cos(psi)`` (along the meridian), the singularity
    at 1 removed by ``rho = 1 - u^2`` and that of ``weight`` at ``rho0`` by ``rho = rho0 +
    v^2``."""
    mid = 0.5 * (1.0 + rho0)

    def outer(u):
        rho = 1.0 - u * u
        s = _sin_psi(rho, rho0)
        return weight(rho) / math.sqrt(max(1.0 - s * s, 1e-300)) * 2.0 * u

    def inner(v):
        rho = rho0 + v * v
        s = _sin_psi(rho, rho0)
        return weight(rho) / math.sqrt(max(1.0 - s * s, 1e-300)) * 2.0 * v

    a = quad(outer, 0.0, math.sqrt(1.0 - mid), limit=400, epsabs=0.0, epsrel=1e-10)[0]
    b = quad(inner, 0.0, math.sqrt(mid - rho0), limit=400, epsabs=0.0, epsrel=1e-10)[0]
    return a + b


def geodesic_isotensoid(radius: float, polar_radius: float, points: int = 201) -> Dome:
    """The geodesic isotensoid dome of a cylinder of ``radius`` with a polar opening of
    ``polar_radius`` (see the module), its meridian at ``points`` radii."""
    big_r, r0 = float(radius), float(polar_radius)
    if not 0.0 <= r0 < big_r:
        raise ValueError("polar_radius: between 0 and the radius")
    rho0 = r0 / big_r
    height = big_r * _integral(lambda rho: 1.0, rho0)
    # radii crowded at both ends, where the meridian turns
    t = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, int(points))))
    rho = rho0 + (1.0 - rho0) * t
    # the height above the end of the cylinder: z(r) = H - int_{r0}^{r} tan(psi) dr
    z = height - np.array([big_r * _integral(lambda x: 1.0, rho0, float(x)) for x in rho])
    z[-1] = 0.0
    psi = np.array([math.asin(min(_sin_psi(x, rho0), 1.0)) for x in rho])
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.degrees(np.arcsin(np.clip(np.where(rho > 0, rho0 / rho, 0.0), -1.0, 1.0)))
        thickness = math.sqrt(1.0 - rho0 * rho0) / np.sqrt(np.maximum(rho * rho - rho0 * rho0, 0.0))
    return Dome(big_r, r0, big_r * rho, z, alpha, psi, thickness, height)


@dataclass
class IsotensoidVessel:
    """A pressure vessel of a cylinder (``radius``, ``length``) between two geodesic
    isotensoid domes with polar openings of ``polar_radius``, wound with the unidirectional
    ``ply`` (helical) and ``hoop_ply`` (the same by default) to burst at
    ``burst_pressure``: its helical angle, its netting thicknesses and its numbers of
    plies, its volume, the mass of its composite, its cylinder as a laminate and the burst
    of that laminate by the failure of its plies. The radius is that of the surface the
    composite is wound on (a liner)."""

    radius: float
    length: float
    polar_radius: float
    burst_pressure: float
    ply: Ply
    hoop_ply: Ply | None = None
    criterion: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.polar_radius < self.radius:
            raise ValueError("polar_radius: between 0 and the radius")
        if not self.length >= 0.0:
            raise ValueError("length: not negative")
        if self.ply.Xt is None:
            raise ValueError("ply: its strength along the fibres (Xt) is needed")
        if self.hoop_ply is None:
            self.hoop_ply = self.ply

    @property
    def helical_angle(self) -> float:
        """The angle of the helical layers on the cylinder, geodesic: ``asin(r0 / R)``."""
        return math.degrees(math.asin(self.polar_radius / self.radius))

    @cached_property
    def netting(self) -> dict[str, float]:
        """The thicknesses of netting (helical, both layers; hoop) at the burst pressure."""
        return netting_cylinder(self.burst_pressure, self.radius, self.helical_angle,
                                self.ply.Xt, None if self.hoop_ply is self.ply
                                else self.hoop_ply.Xt)  # fmt: skip

    @property
    def helical_plies(self) -> int:
        """The plies of the helical layers (an even number: pairs at ``±alpha``)."""
        return 2 * math.ceil(self.netting["helical"] / (2.0 * self.ply.thickness) - 1e-9)

    @property
    def hoop_plies(self) -> int:
        return max(0, math.ceil(self.netting["hoop"] / self.hoop_ply.thickness - 1e-9))

    @cached_property
    def dome(self) -> Dome:
        return geodesic_isotensoid(self.radius, self.polar_radius)

    def volume(self) -> float:
        """The volume within the vessel (the cylinder and both domes)."""
        return math.pi * self.radius**2 * self.length + 2.0 * self.dome.volume()

    def laminate(self, helical: int | None = None, hoop: int | None = None,
                 order: str = "alternate") -> Laminate:  # fmt: skip
        """The wall of the cylinder from the inside: ``helical`` plies (pairs ``+alpha,
        -alpha``) and ``hoop`` plies (90°), the numbers of netting by default, ``order``
        ``"alternate"`` (pairs and hoops in turn, the hoops spread among them) or
        ``"hoop_outside"``."""
        nh = self.helical_plies if helical is None else int(helical)
        nc = self.hoop_plies if hoop is None else int(hoop)
        a = self.helical_angle
        pairs = [[Layer(self.ply, a), Layer(self.ply, -a)] for _ in range(nh // 2)]
        hoops = [Layer(self.hoop_ply, 90.0) for _ in range(nc)]
        if order == "hoop_outside":
            return Laminate([x for p in pairs for x in p] + hoops)
        if order != "alternate":
            raise ValueError("order: 'alternate' or 'hoop_outside'")
        layers = []
        k = len(pairs)
        for i, pair in enumerate(pairs):
            layers.extend(pair)
            share = round((i + 1) * nc / max(k, 1)) - round(i * nc / max(k, 1))
            layers.extend(hoops[:share])
            hoops = hoops[share:]
        return Laminate(layers + hoops)

    def loads(self, pressure: float | None = None) -> tuple[float, float, float]:
        """The resultants of the cylinder at ``pressure`` (the burst pressure by default):
        ``(p R / 2, p R, 0)``, x along the axis."""
        p = self.burst_pressure if pressure is None else float(pressure)
        return (0.5 * p * self.radius, p * self.radius, 0.0)

    def burst(self, laminate: Laminate | None = None) -> dict[str, float]:
        """The pressures at which the plies of the cylinder first fail (``first``, the
        cracking of the matrix) and at which the last fail (``last``, the burst), by the
        failure of its plies, the wall a membrane (its curvatures held: the cylinder); their
        ratios to the burst pressure of design."""
        lam = self.laminate() if laminate is None else laminate
        unit = self.loads(1.0)
        first = lam.first_ply_failure(unit, criterion=self.criterion, held=True).load_factor
        last = lam.last_ply_failure(unit, criterion=self.criterion, held=True).load_factor
        return {"first": first, "last": last, "first_ratio": first / self.burst_pressure,
                "last_ratio": last / self.burst_pressure}  # fmt: skip

    def composite_mass(self, laminate: Laminate | None = None) -> dict[str, float]:
        """The mass of the composite: the cylinder (``cylinder``), the helical layers of
        both domes (``domes``, thicker towards the openings, the fibres conserved; their
        hoop layers stop at the cylinder) and the ``total``."""
        nh, nc = self.helical_plies, self.hoop_plies
        if laminate is not None:
            angles = np.array([layer.angle for layer in laminate.layers])
            nh = int(np.sum(np.abs(np.abs(angles) - 90.0) > 1e-9))
            nc = len(angles) - nh
        th, tc = nh * self.ply.thickness, nc * self.hoop_ply.thickness
        cylinder = 2.0 * math.pi * self.radius * self.length * (
            th * self.ply.density + tc * self.hoop_ply.density)  # fmt: skip
        domes = 2.0 * self.dome.helical_volume(th) * self.ply.density
        return {"cylinder": cylinder, "domes": domes, "total": cylinder + domes}
