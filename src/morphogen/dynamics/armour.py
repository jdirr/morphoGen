"""Closed forms of impacts on layered armour: the areal density of a stack, the waves that
cross its layers, the fibres struck across, and the velocity of a projectile that
perforates (the sandwiches of :mod:`morphogen.models.sandwich`).

* **Areal density.** The mass of a stack per unit area, ``sum rho_i t_i``, of the layers
  or of the voxels of a realization (:func:`areal_density`), by which armours are compared.
* **Waves across the layers.** A plane wave of uniaxial strain travels at ``c = sqrt(M /
  rho)``, ``M = E (1 - nu) / ((1 + nu) (1 - 2 nu))`` (``sqrt(E / rho)`` along a bar), and
  a layer opposes it its impedance ``Z = rho c`` (:func:`wave_speed`, :func:`impedance`). A
  wave of stress ``sigma`` that meets an interface from ``Z_1`` to ``Z_2`` is transmitted as
  ``2 Z_2 / (Z_1 + Z_2) sigma`` and reflected as ``(Z_2 - Z_1) / (Z_1 + Z_2) sigma``, which
  keeps the flux of energy ``sigma^2 / Z`` (Meyers 1994; :func:`transmission`): a
  hard layer on a soft one sends most of the stress back as tension, and a soft layer
  between hard ones lets little of it through (:func:`transmitted_stresses`, the first
  front across a stack). Two bodies that meet at the velocity ``v`` start from the stress
  ``v Z_p Z_t / (Z_p + Z_t)`` at their contact, the velocity of the interface the same on
  both sides (:func:`impact_stress`).
* **Fibres struck across.** A yarn struck transversely at the velocity ``V`` (Smith,
  McCrackin & Schiefer 1958): a wave of strain runs along it at ``c = sqrt(E / rho)``,
  leaving the strain ``epsilon`` and drawing the yarn toward the impact at ``c epsilon``;
  behind it, a transverse wave runs at ``c sqrt(epsilon (1 + epsilon))`` with respect to
  the stretched yarn, ``U = c (sqrt(epsilon (1 + epsilon)) - epsilon)`` in the laboratory
  (:func:`transverse_wave_speed`), and the yarn is straight between it and the
  projectile. No yarn crosses the point of impact: the yarn drawn through the transverse
  front makes the inclined length, ``sqrt(U^2 + V^2) = U + c epsilon``, whence ``V = c
  sqrt(2 epsilon sqrt(epsilon (1 + epsilon)) - epsilon^2)`` (:func:`smith_velocity`, and
  its inverse :func:`smith_strain`); the yarn breaks at the impact beyond the velocity of
  its failure strain (:func:`critical_velocity`). Cunniff (1999) found the ballistic
  limits of fabrics of different fibres to scale as ``U*^(1/3)``, ``U* = (sigma epsilon /
  (2 rho)) sqrt(E / rho)``: the energy that a fibre stores per unit mass up to failure
  times the speed at which the strain spreads (:func:`cunniff_velocity`).
* **Residual velocity.** A projectile that perforates a plate at ``v_s``, above its
  ballistic limit ``v_bl``, leaves at ``v_r = a (v_s^p - v_bl^p)^(1/p)`` (Lambert & Jonas
  1976); ``p = 2`` and ``a = m / (m + m_plug)`` for a plug of mass ``m_plug`` driven out
  with a projectile of mass ``m``, from the conservation of energy and momentum (Recht &
  Ipson 1963) (:func:`residual_velocity`).

Any consistent units: SI (Pa, kg/m³, m/s), or those of the explicit runs (MPa, t/mm³,
mm/s).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from morphogen.image import VoxelImage
from morphogen.library.units import unit_value


def _positive(value, name: str) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError(f"{name}: positive numbers, got {value!r}")
    return a


def _scalar(a: np.ndarray):
    return float(a) if np.ndim(a) == 0 else a


def areal_density(layers, densities=None, *, axis: int = 2, unit: str | None = None):
    """The mass per unit area of a stack: of its layers, ``(thickness, density)`` pairs,
    ``sum rho_i t_i`` in the units of the densities times those of the thicknesses; or of a
    voxel image of phases (``layers``) and the density of each of its phases
    (``densities``, a mapping; the phases it leaves out weigh nothing), summed along
    ``axis`` and averaged over the plane. The lengths of an image are in ``unit`` (that of
    its domain by default): with a known unit they are turned into metres, so that
    densities in kg/m³ give kg/m²."""
    if isinstance(layers, VoxelImage):
        if not isinstance(densities, dict):
            raise ValueError("densities: a mapping of the phases of the image to their density")
        if axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        data = np.asarray(layers.data)
        if data.dtype.kind not in "iub":
            raise ValueError("areal_density: an image of phases (integers)")
        counts = np.bincount(data.ravel().astype(np.int64), minlength=256)
        mass = sum(float(densities[k]) * float(counts[int(k)]) for k in densities
                   if 0 <= int(k) < len(counts))  # fmt: skip
        if unit is None:  # that of the domain of the realization
            domain = (layers.metadata or {}).get("domain") or {}
            unit = str(domain.get("unit") or "")
        scale = unit_value(unit, "length") if unit else 1.0
        columns = data.size / data.shape[axis]
        return mass * float(layers.spacing[axis]) * scale / columns
    pairs = np.asarray(layers, dtype=float).reshape(-1, 2)
    if densities is not None:
        raise ValueError("densities: only with an image (the layers give theirs)")
    t, rho = pairs[:, 0], pairs[:, 1]
    if np.any(t <= 0.0) or np.any(rho < 0.0) or not np.all(np.isfinite(pairs)):
        raise ValueError("areal_density: thicknesses > 0 and densities >= 0")
    return float(np.sum(t * rho))


def wave_speed(modulus, density, poisson=0.0, *, wave: str = "plate"):
    """The speed of a longitudinal wave: ``sqrt(M / rho)`` in uniaxial strain (``plate``,
    the wave across a layer: ``M = E (1 - nu) / ((1 + nu) (1 - 2 nu))``) or ``sqrt(E /
    rho)`` along a bar or a fibre (``bar``)."""
    e, rho = _positive(modulus, "modulus"), _positive(density, "density")
    nu = np.asarray(poisson, dtype=float)
    if wave not in ("plate", "bar"):
        raise ValueError("wave: plate or bar")
    if wave == "bar":
        return _scalar(np.sqrt(e / rho))
    if np.any(nu <= -1.0) or np.any(nu >= 0.5):
        raise ValueError("poisson: in (-1, 0.5)")
    m = e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return _scalar(np.sqrt(m / rho))


def impedance(modulus, density, poisson=0.0, *, wave: str = "plate"):
    """The impedance ``rho c`` of a material to a longitudinal wave (:func:`wave_speed`)."""
    return _scalar(np.asarray(density, dtype=float)
                   * np.asarray(wave_speed(modulus, density, poisson, wave=wave)))  # fmt: skip


def transmission(z1, z2) -> tuple[float, float]:
    """The shares of the stress of a wave transmitted and reflected at an interface from a
    medium of impedance ``z1`` into one of ``z2``: ``2 z2 / (z1 + z2)`` and ``(z2 - z1) /
    (z1 + z2)`` (a negative share: a compression sent back as tension)."""
    a, b = float(_positive(z1, "z1")), float(_positive(z2, "z2"))
    return 2.0 * b / (a + b), (b - a) / (a + b)


def transmitted_stresses(impedances, stress: float = 1.0) -> np.ndarray:
    """The stress of the first front of a wave in each layer of a stack (their
    impedances, in the order it crosses them) when it enters the first with ``stress``:
    the product of the shares transmitted at the interfaces it crossed, before any
    reflection comes back."""
    z = _positive(impedances, "impedances").reshape(-1)
    out = np.empty(len(z))
    out[0] = float(stress)
    for k in range(1, len(z)):
        out[k] = out[k - 1] * transmission(z[k - 1], z[k])[0]
    return out


def impact_stress(velocity, z_projectile, z_target):
    """The stress at the contact of two bodies that meet at ``velocity`` (impedances
    ``z_projectile`` and ``z_target``): ``v Z_p Z_t / (Z_p + Z_t)``, until a wave comes
    back from a free face."""
    v = np.asarray(velocity, dtype=float)
    zp, zt = _positive(z_projectile, "z_projectile"), _positive(z_target, "z_target")
    return _scalar(v * zp * zt / (zp + zt))


def transverse_wave_speed(strain, wave_speed):
    """The speed of the transverse wave of a yarn struck across, in the laboratory, behind
    the strain ``strain`` (Smith et al. 1958): ``c (sqrt(e (1 + e)) - e)``, ``c`` the speed
    of the strain wave along it."""
    e = np.asarray(strain, dtype=float)
    if np.any(e < 0.0):
        raise ValueError("strain: >= 0")
    c = _positive(wave_speed, "wave_speed")
    return _scalar(c * (np.sqrt(e * (1.0 + e)) - e))


def smith_velocity(strain, wave_speed):
    """The transverse velocity of the impact that strains a yarn by ``strain`` (Smith et
    al. 1958): ``c sqrt(2 e sqrt(e (1 + e)) - e^2)``."""
    e = np.asarray(strain, dtype=float)
    if np.any(e < 0.0):
        raise ValueError("strain: >= 0")
    c = _positive(wave_speed, "wave_speed")
    return _scalar(c * np.sqrt(2.0 * e * np.sqrt(e * (1.0 + e)) - e * e))


def smith_strain(velocity, wave_speed):
    """The strain of a yarn struck across at ``velocity`` (the inverse of
    :func:`smith_velocity`, which grows with the strain)."""
    v = np.asarray(velocity, dtype=float)
    c = np.broadcast_to(_positive(wave_speed, "wave_speed"), v.shape)
    if np.any(v < 0.0) or not np.all(np.isfinite(v)):
        raise ValueError("velocity: >= 0")
    out = np.zeros(v.shape)
    for idx in np.ndindex(v.shape):
        target = float(v[idx]) / float(c[idx])
        if target == 0.0:
            continue
        hi = 1e-3
        while float(smith_velocity(hi, 1.0)) < target:
            hi *= 2.0

        def gap(e, target=target):
            return float(smith_velocity(e, 1.0)) - target

        out[idx] = brentq(gap, 0.0, hi, xtol=1e-15, rtol=1e-13)
    return _scalar(out)


def critical_velocity(failure_strain, wave_speed):
    """The transverse velocity beyond which a yarn breaks at the impact: that of its
    failure strain (:func:`smith_velocity`)."""
    return smith_velocity(failure_strain, wave_speed)


def cunniff_velocity(strength, failure_strain, modulus, density):
    """Cunniff's (1999) velocity of a fibre, ``U*^(1/3)``, ``U* = (sigma epsilon / (2
    rho)) sqrt(E / rho)``, by which the ballistic limits of fabrics of different fibres
    scale."""
    s, e = _positive(strength, "strength"), _positive(failure_strain, "failure_strain")
    modulus, rho = _positive(modulus, "modulus"), _positive(density, "density")
    return _scalar(np.cbrt(s * e / (2.0 * rho) * np.sqrt(modulus / rho)))


def residual_velocity(velocity, ballistic_limit, *, a: float = 1.0, p: float = 2.0,
                      plug_ratio: float | None = None):  # fmt: skip
    """The velocity of a projectile after it perforates a plate at ``velocity``,
    ``a (v^p - v_bl^p)^(1/p)`` (Lambert & Jonas 1976), zero up to the ballistic limit
    ``v_bl``; ``plug_ratio``, the mass of the plug over that of the projectile, sets ``a =
    1 / (1 + plug_ratio)`` and ``p = 2`` (Recht & Ipson 1963)."""
    v = np.asarray(velocity, dtype=float)
    vbl = float(ballistic_limit)
    if not (math.isfinite(vbl) and vbl >= 0.0) or np.any(v < 0.0):
        raise ValueError("residual_velocity: velocities >= 0")
    if plug_ratio is not None:
        if not plug_ratio >= 0.0:
            raise ValueError("plug_ratio: >= 0")
        a, p = 1.0 / (1.0 + float(plug_ratio)), 2.0
    if not (a > 0.0 and p > 0.0):
        raise ValueError("residual_velocity: a > 0 and p > 0")
    excess = np.clip(v**p - vbl**p, 0.0, None)
    return _scalar(a * excess ** (1.0 / p))
