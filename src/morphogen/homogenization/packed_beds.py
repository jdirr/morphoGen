"""Flow through packed beds of grains: the permeability of Kozeny and Carman, Darcy's flow rate
through a bed, the localization of the flow in its pores, and the extraction of soluble matter
from its grains (the espresso puck of :mod:`morphogen.models.coffee`).

**Kozeny and Carman.** A bed of porosity ``e`` whose pores have the walls ``S_V`` per unit
volume of the bed (the specific surface of its grains, measured on the realization) has the
permeability ``k = e^3 / (K S_V^2)``, Kozeny's constant ``K = 5`` (Carman 1937): for spheres
of diameter ``d``, ``S_V = 6 (1 - e) / d`` and ``k = e^3 d^2 / (180 (1 - e)^2)``
(:func:`kozeny_carman`).

**Darcy.** Under a pressure drop ``dP`` across a bed of height ``H`` and permeability ``k``,
the water of viscosity ``eta`` flows at the filtration velocity ``q = k dP / (eta H)``, the
flow rate ``Q = q A`` through the section ``A`` of the basket (:func:`darcy_flow`). The
defaults are those of an espresso: 9 bar across the bed (Cameron et al. 2020), a bed of 8.4 mm
and water of 0.315 mPa s (Grudeva, Moroney & Foster 2026, Table 1), a basket of 58 mm (an
assumption).

**Localization of the flow.** The velocity field of the Stokes flow through the pores
(:func:`morphogen.homogenization.flow.stokes_flow`) shows how evenly the pores carry the flow
along the axis: with the voxels of the pores sorted by their axial velocity, the share of
the flux ``F(f)`` carried by the fastest fraction ``f`` of the pore volume (the channelling
index, ``F(0.1)``: 0.1 for a plug flow; ``1.5 f - f^3 / 2 = 0.1495`` for the Poiseuille flow
between two plates, ``2 f - f^2 = 0.19`` in a tube), the fraction of the pore volume that
carries half of the flux (0.347 between plates, ``1 - 1/sqrt(2) = 0.293`` in a tube), the
Gini coefficient of the flux over the pore volume, ``2 int F - 1`` (0 for a plug flow, 1/4
between plates, 1/3 in a tube), and the participation number of the kinetic energy ``(sum
e)^2 / (N sum e^2)`` (Andrade et al. 1997; 7/10 between plates, 5/9 in a tube; small when a
few channels carry the flow) (:func:`flow_localization`).

**Percolation of a bed.** :func:`bed_flow` measures a voxel image of a bed: its porosity,
the connected pores and those that join its faces along the axis, the specific surface of
the pores, the geometric tortuosity, the permeability along the axis by the lattice
Boltzmann method against that of Kozeny and Carman of the measured porosity and surface,
the localization of the flow and Darcy's flow rate through a bed of a given height.

**Extraction.** The water dissolves the soluble matter of the grains as it flows (Moroney et
al. 2015; Cameron et al. 2020): along the bed (``z`` from the inlet), the concentration ``c``
of the water obeys ``e dc/dt + q dc/dz = sum_i b_i G_i``, each family of grains ``i``
(spheres of radius ``a_i``, of the fraction ``phi_i`` of the bed, of the surface ``b_i = 3
phi_i / a_i`` per unit volume) holding the concentration ``c_s`` of solubles, which
diffuses in it (``dc_s/dt = D_s lap(c_s)``) and leaves its surface at the rate ``G = k
c_s (c_s - c) (c_sat - c)`` (Cameron et al. 2020, Eq. 16, the diffusion in the water
neglected). :func:`extraction` solves it by lines (upwind finite volumes along the bed,
finite volumes along the radius of the grains, an implicit integrator): the concentration at
the outlet, the extraction yield and the mass balance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from morphogen import units
from morphogen.analysis.connectivity import connected_components
from morphogen.analysis.morphology import geometric_tortuosity
from morphogen.analysis.surface import specific_surface
from morphogen.image import VoxelImage

__all__ = [
    "ESPRESSO",
    "Extraction",
    "bed_flow",
    "darcy_flow",
    "darcy_permeability",
    "extraction",
    "flow_localization",
    "kozeny_carman",
]

#: An espresso (SI units): 9 bar across a bed of 8.4 mm, a basket of 58 mm, water of 0.315 mPa s
ESPRESSO = {"pressure": 9.0e5, "diameter": 0.058, "viscosity": 3.15e-4, "height": 0.0084}


def kozeny_carman(porosity, specific_surface, constant: float = 5.0):
    """The permeability of Kozeny and Carman, ``e^3 / (K S_V^2)``: ``S_V`` the area of the
    walls of the pores per unit volume of the bed, in the inverse unit of length of the
    permeability's square root; ``K`` Kozeny's constant (5, Carman 1937)."""
    e = np.asarray(porosity, dtype=float)
    s = np.asarray(specific_surface, dtype=float)
    return e**3 / (constant * s**2)


def darcy_flow(
    permeability: float,
    *,
    height: float = ESPRESSO["height"],
    pressure: float = ESPRESSO["pressure"],
    diameter: float = ESPRESSO["diameter"],
    viscosity: float = ESPRESSO["viscosity"],
    volume: float | None = None,
) -> dict[str, float]:
    """Darcy's law through a bed (SI units): the permeability (m^2), the height of the bed
    (m), the pressure drop across it (Pa), the diameter of the basket (m) and the viscosity of
    the water (Pa s). Returns the filtration velocity ``q`` (m/s), the flow rate ``Q`` (m^3/s,
    and ``flow_rate_ml_s`` in mL/s) and, with a ``volume`` (m^3), the time to pass it (s)."""
    q = permeability * pressure / (viscosity * height)
    area = math.pi * diameter**2 / 4.0
    out = {
        "darcy_velocity": float(q),
        "flow_rate": float(q * area),
        "flow_rate_ml_s": float(q * area * 1e6),
    }
    if volume is not None:
        out["time"] = float(volume / (q * area)) if q > 0 else math.inf
    return out


def darcy_permeability(
    flow_rate: float,
    *,
    height: float = ESPRESSO["height"],
    pressure: float = ESPRESSO["pressure"],
    diameter: float = ESPRESSO["diameter"],
    viscosity: float = ESPRESSO["viscosity"],
) -> float:
    """The permeability (m^2) of a bed that passes the flow rate ``Q`` (m^3/s) under a pressure
    drop: the inverse of :func:`darcy_flow`, ``k = Q eta H / (A dP)``."""
    area = math.pi * diameter**2 / 4.0
    return float(flow_rate * viscosity * height / (area * pressure))


def flow_localization(field, fluid, direction=(0.0, 0.0, 1.0), fractions=(0.1,)) -> dict:
    """How evenly the pores carry a flow (see the module): ``field`` the velocity at each voxel
    (x, y, z, 3), ``fluid`` the voxels of the pores, ``direction`` that of the mean flow.
    Returns, for each fraction ``f`` of ``fractions``, the share of the flux carried by the
    fastest ``f`` of the pore volume (``flux_share_<f>``; the channelling index is that of
    0.1), the fraction of the pore volume that carries half of the flux
    (``half_flux_volume``), the Gini coefficient of the flux (``gini``), the participation
    number of the kinetic energy (``participation``) and the share of the pore volume where
    the fluid flows backwards (``backflow``)."""
    v = np.asarray(field, dtype=float)
    mask = np.asarray(fluid, dtype=bool)
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    axial = v[mask] @ u
    n = axial.size
    if n == 0:
        raise ValueError("flow_localization: no voxel of the pores")
    total = float(axial.sum())
    if not total > 0.0:
        raise ValueError("flow_localization: no flux along the direction")
    fastest = np.sort(axial)[::-1]
    cumulative = np.cumsum(fastest) / total
    out: dict[str, float] = {}
    for f in fractions:
        k = round(float(f) * n)
        out[f"flux_share_{f:g}"] = float(cumulative[k - 1]) if k > 0 else 0.0
    out["channelling_index"] = out.get("flux_share_0.1", _share(cumulative, 0.1))
    out["half_flux_volume"] = float((np.searchsorted(cumulative, 0.5) + 1) / n)
    # the area under F(f) by the midpoint rule over the voxels
    out["gini"] = float(2.0 * (cumulative.sum() - 0.5 * cumulative[-1]) / n - 1.0)
    energy = np.sum(v[mask] ** 2, axis=1)
    out["participation"] = float(energy.sum() ** 2 / (n * np.sum(energy**2)))
    out["backflow"] = float(np.mean(axial < 0.0))
    return out


def _share(cumulative: np.ndarray, f: float) -> float:
    k = round(f * cumulative.size)
    return float(cumulative[k - 1]) if k > 0 else 0.0


def bed_flow(
    image: VoxelImage,
    *,
    pores=0,
    axis: int = 2,
    length_unit: float | None = None,
    height: float = ESPRESSO["height"],
    pressure: float = ESPRESSO["pressure"],
    diameter: float = ESPRESSO["diameter"],
    viscosity: float = ESPRESSO["viscosity"],
    volume: float | None = 40e-6,
    tol: float = 1e-4,
    max_steps: int | None = None,
) -> dict[str, float]:
    """The percolation of water through a bed (a periodic voxel image whose ``pores`` are a
    phase or several; see the module): ``porosity``, ``connected_pores`` (the share of the
    pores in their largest connected part), ``percolates`` (whether the pores join the faces
    across ``axis``), ``specific_surface`` (the area of the walls of the pores per unit
    volume, in the inverse unit of the image), ``tortuosity`` (geometric, along ``axis``),
    ``permeability`` (along ``axis``, lattice Boltzmann, in the squared unit of the image),
    ``kozeny_carman`` (of the measured porosity and surface) and their ratio, the localization
    of the flow (:func:`flow_localization`) and Darcy's flow (:func:`darcy_flow`) through a bed
    of ``height`` (m), the unit of the image being ``length_unit`` metres (by default that
    of its domain, else a micrometre), and the time to pass a ``volume`` (40 mL by
    default)."""
    from morphogen.homogenization.flow import pore_mask, stokes_flow

    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError("axis: 0, 1 or 2")
    if length_unit is None:
        length_unit = units.length_unit(units.unit_of(image), 1e-6)
    data = np.asarray(image.data)
    phases = np.atleast_1d(np.asarray(pores)).astype(np.int64)
    fluid = pore_mask(image, pores=phases)
    if len(phases) == 1:
        indicator = image
        pore_phase = int(phases[0])
    else:  # several phases of pores: one phase of an image of the pores
        indicator = image.with_data(fluid.astype(np.uint8))
        pore_phase = 1
    porosity = float(fluid.mean())
    comp = connected_components(indicator, pore_phase)
    out: dict[str, float] = {
        "porosity": porosity,
        "connected_pores": float(comp.sizes.max() / fluid.sum()) if fluid.any() else 0.0,
        "percolates": float(comp.percolating["xyz"[axis]]),
        "specific_surface": float(specific_surface(indicator, pore_phase)),
    }
    out["tortuosity"] = float(geometric_tortuosity(indicator, pore_phase, axis))
    unit = np.zeros(3)
    unit[axis] = 1.0
    flow = stokes_flow(image, unit, pores=phases, tol=tol, max_steps=max_steps, fields=True)
    k = float(flow.velocity[axis])
    out["permeability"] = k
    out["lbm_error"] = float(flow.error)
    kc = float(kozeny_carman(porosity, out["specific_surface"]))
    out["kozeny_carman"] = kc
    out["permeability_over_kozeny_carman"] = k / kc if kc > 0 else math.nan
    if k > 0.0:
        out.update(flow_localization(flow.field, fluid, unit))
    darcy = darcy_flow(
        k * length_unit**2,
        height=height,
        pressure=pressure,
        diameter=diameter,
        viscosity=viscosity,
        volume=volume,
    )
    out["permeability_m2"] = k * length_unit**2
    out.update(darcy)
    del data
    return out


# -- extraction -----------------------------------------------------------------------------------


@dataclass
class Extraction:
    """The extraction of a bed (:func:`extraction`): the ``times`` (s), the concentration of
    the water at the outlet (kg/m^3), the mass extracted (kg) and its share of the dry mass of
    the coffee (the extraction yield ``EY``), the solubles left in each family of grains
    (kg/m^3 of grain, their means) and the relative error of the mass balance."""

    times: np.ndarray
    outlet: np.ndarray
    extracted: np.ndarray
    yield_: np.ndarray
    left: np.ndarray
    balance: float


def extraction(
    radii,
    fractions,
    *,
    darcy_velocity: float,
    porosity: float | None = None,
    height: float = ESPRESSO["height"],
    diameter: float = ESPRESSO["diameter"],
    time: float = 30.0,
    diffusivity: float = 6.25e-10,
    rate: float = 6.0e-7,
    saturation: float = 212.4,
    solubles: float = 310.0,
    grain_density: float = 1000.0,
    cells: int = 40,
    shells: int = 12,
    outputs: int = 61,
) -> Extraction:
    """The extraction of the solubles of a bed of grains by the water that flows through it
    (see the module; SI units): the ``radii`` (m) of the families of grains and the
    ``fractions`` of the bed they fill, the filtration velocity ``q`` (m/s), the porosity
    (default: one less the fractions), the height of the bed and the diameter of the
    basket (m), the duration (s); the diffusivity of the solubles in the grains ``D_s``
    (m^2/s) and the rate constant ``k`` of their dissolution (m^7 kg^-2 s^-1): those fitted by
    Cameron et al. (2020, Eq. 28) to espresso, 6.25e-10 and 6e-7; the concentration at
    saturation ``c_sat`` (kg/m^3; 212.4, from the tables of Cameron et al. 2020 as quoted by
    Lee et al. 2022), the initial concentration of solubles in the grains ``c_s0`` (kg/m^3;
    310, Grudeva, Moroney & Foster 2026, Table 1) and the density of the dry grains (kg/m^3,
    for the yield: 1000 is an assumption, for which the largest yield ``c_s0 / rho`` is 0.31,
    near the upper limit of about 30 % of Cameron et al. 2020). The bed is cut into
    ``cells`` finite volumes along its height and each grain into ``shells`` along its
    radius; the water enters free of solubles and the bed starts filled with it."""
    from scipy.integrate import solve_ivp

    a = np.atleast_1d(np.asarray(radii, dtype=float))
    phi = np.atleast_1d(np.asarray(fractions, dtype=float))
    if a.shape != phi.shape or not len(a):
        raise ValueError("extraction: as many radii as fractions")
    if np.any(a <= 0) or np.any(phi < 0) or not phi.sum() < 1.0:
        raise ValueError("extraction: positive radii, fractions of a sum below 1")
    eps = 1.0 - float(phi.sum()) if porosity is None else float(porosity)
    q = float(darcy_velocity)
    m, nz, nr = len(a), int(cells), int(shells)
    dz = height / nz
    b = 3.0 * phi / a  # the area of each family per unit volume of the bed
    # the shells of each family: radii of their faces, their volumes and the conductances
    faces = a[:, None] * np.linspace(0.0, 1.0, nr + 1)[None, :]
    vol = 4.0 * math.pi * (faces[:, 1:] ** 3 - faces[:, :-1] ** 3) / 3.0
    mid = 0.5 * (faces[:, 1:] + faces[:, :-1])
    cond = 4.0 * math.pi * faces[:, 1:-1] ** 2 / (mid[:, 1:] - mid[:, :-1])  # m^3 / (m^2) * m
    grains = phi / (4.0 * math.pi * a**3 / 3.0)  # the number of grains per unit volume

    area = math.pi * diameter**2 / 4.0

    def unpack(y):
        c = y[:nz]
        cs = y[nz:-1].reshape(m, nz, nr)
        return c, cs

    def rhs(_t, y):
        c, cs = unpack(y)
        surface = cs[:, :, -1]
        g = rate * surface * (surface - c[None, :]) * (saturation - c[None, :])
        dc = np.empty(nz)
        upstream = np.concatenate([[0.0], c[:-1]])
        dc[:] = (-q * (c - upstream) / dz + np.sum(b[:, None] * g, axis=0)) / eps
        dcs = np.zeros_like(cs)
        flux = diffusivity * cond[:, None, :] * (cs[:, :, 1:] - cs[:, :, :-1])  # outwards: -
        dcs[:, :, :-1] += flux
        dcs[:, :, 1:] -= flux
        dcs[:, :, -1] -= (4.0 * math.pi * a[:, None] ** 2) * g
        dcs /= vol[:, None, :]
        return np.concatenate([dc, dcs.ravel(), [q * area * c[-1]]])  # and the mass out

    y0 = np.concatenate([np.zeros(nz), np.full(m * nz * nr, float(solubles)), [0.0]])
    times = np.linspace(0.0, float(time), int(outputs))
    sol = solve_ivp(rhs, (0.0, float(time)), y0, method="BDF", t_eval=times, rtol=1e-6,
                    atol=1e-9 * float(solubles))  # fmt: skip
    if not sol.success:
        raise RuntimeError(f"extraction: the integrator failed ({sol.message})")
    outlet = sol.y[nz - 1]
    extracted = sol.y[-1]  # the mass that left the outlet, integrated with the rest
    dry = float(phi.sum()) * area * height * grain_density
    cs = sol.y[nz:-1].reshape(m, nz, nr, -1)
    held = np.einsum("fzrt,fr->ft", cs, vol) * grains[:, None] * dz * area  # kg per family
    left = held / (phi[:, None] * area * height)  # their mean concentrations
    water = eps * area * dz * sol.y[:nz].sum(axis=0)
    initial = float(solubles) * float(phi.sum()) * area * height
    balance = float(np.max(np.abs(held.sum(axis=0) + water + extracted - initial)) / initial)
    return Extraction(times, outlet, extracted, extracted / dry, left, balance)
