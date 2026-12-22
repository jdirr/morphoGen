"""Acoustics of porous media: the parameters of the equivalent fluid of a rigid porous
frame from its microstructure, and the sound absorption of a layer.

Sound in the air (or any fluid) that saturates a rigid porous frame, at wavelengths much
longer than the pores, is that of an *equivalent fluid* with a complex dynamic density
``rho(omega)`` (viscous and inertial effects) and bulk modulus ``K(omega)`` (thermal
effects). The semi-phenomenological model of Johnson, Koplik & Dashen (1987), Champoux &
Allard (1991) and Lafarge et al. (1997) — JCAL — gives them from six parameters of the
geometry of the pores, each the result of a static problem on the microstructure:

============================  ==============  =============================================
parameter                     symbol          problem
============================  ==============  =============================================
porosity                      ``phi``         the volume fraction of the pores
static permeability           ``k0``          Stokes flow (:mod:`~morphogen.homogenization.
                                              flow`): Darcy's law, the resistivity
                                              ``sigma = eta / k0``
tortuosity                    ``alpha_inf``   potential flow: the conduction of the pore
                                              fluid between insulating walls, ``alpha_inf
                                              = phi / s*`` (``s*``: its apparent
                                              conductivity for a unit one)
viscous length                ``Lambda``      the same field ``E``: ``2 int_V E^2 dV /
                                              int_S E^2 dS``, measured by moving the walls
thermal length                ``Lambda'``     ``2 V / S`` of the pores
static thermal permeability   ``k0'``         ``lap(theta) = -1`` in the pores, ``theta =
                                              0`` on the walls: ``k0' = <theta>``
============================  ==============  =============================================

(:func:`acoustic_parameters`; lengths in the unit of the spacing of the image,
permeabilities in its square). With the time dependence ``exp(i omega t)``, the viscosity
``eta``, density ``rho0``, Prandtl number ``Pr``, ratio of specific heats ``gamma`` and
pressure ``P0`` of the fluid,

    rho(omega) = (alpha_inf rho0 / phi) [1 + (eta phi / (i omega rho0 alpha_inf k0))
                  sqrt(1 + i 4 alpha_inf^2 k0^2 rho0 omega / (eta Lambda^2 phi^2))],
    K(omega) = (gamma P0 / phi) / (gamma - (gamma - 1) / [1 + (eta phi / (i omega rho0 Pr
                k0')) sqrt(1 + i 4 k0'^2 rho0 omega Pr / (eta Lambda'^2 phi^2))])

(:func:`equivalent_fluid`; without ``k0'``, the model of Johnson, Champoux and Allard:
``k0' = phi Lambda'^2 / 8``, the value of circular pores). The characteristic impedance
``Z_c = sqrt(rho K)`` and the wavenumber ``k = omega sqrt(rho / K)`` give the surface
impedance ``-i Z_c cot(k d)`` of a layer of thickness ``d`` on a rigid wall and its
absorption coefficient at normal incidence, ``1 - |(Z_s - Z_0) / (Z_s + Z_0)|^2``
(:func:`absorption`). The exact responses of slits and of circular tubes
(:func:`pore_response`; Zwikker & Kosten 1949, Stinson 1991) are the references of the
model.

The static thermal permeability is also the mean survival time of a species that
diffuses in the pores and is absorbed by their walls, times its diffusivity (the trapping
constant of diffusion-controlled reactions: Torquato 2002).

References: D. L. Johnson, J. Koplik, R. Dashen, J. Fluid Mech. 176 (1987) 379; Y.
Champoux, J.-F. Allard, J. Appl. Phys. 70 (1991) 1975; D. Lafarge, P. Lemarinier, J.-F.
Allard, V. Tarnow, J. Acoust. Soc. Am. 102 (1997) 1995; J.-F. Allard, N. Atalla,
Propagation of Sound in Porous Media, 2nd ed., Wiley (2009); M. R. Stinson, J. Acoust.
Soc. Am. 89 (1991) 550; C. Perrot, F. Chevillotte, R. Panneton, J. Appl. Phys. 103
(2008) 024909.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from morphogen._jit import njit, prange
from morphogen.homogenization.core import VOIGT_NAMES, Loading
from morphogen.homogenization.elements import VOIGT
from morphogen.homogenization.flow import permeability_tensor, pore_mask
from morphogen.homogenization.materials import Material
from morphogen.image import VoxelImage
from morphogen.stopping import checkpoint

__all__ = [
    "AIR",
    "PARAMETERS",
    "REFERENCE_CURVE",
    "THIRD_OCTAVES",
    "Fluid",
    "absorption",
    "acoustic_parameters",
    "along_axis",
    "band_loss",
    "equivalent_fluid",
    "maa_panel",
    "panel_transmission",
    "perforated_panel",
    "pore_response",
    "thermal_permeability",
    "weighted_reduction",
]

#: The scalar results of :func:`acoustic_parameters` (columns of the tables of results
#: and quantities of the statistics of RVE studies)
PARAMETERS = (
    "porosity",
    "permeability",
    "tortuosity",
    "viscous_length",
    "thermal_length",
    "thermal_permeability",
    "specific_surface",
    *(f"permeability{i}" for i in (1, 2, 3)),
    *(f"tortuosity{i}" for i in (1, 2, 3)),
    *(f"viscous_length{i}" for i in (1, 2, 3)),
    *(f"k{name}" for name in VOIGT_NAMES),
)


@dataclass(frozen=True)
class Fluid:
    """The fluid that saturates the pores (SI units): ``density``, dynamic ``viscosity``,
    ratio of specific heats ``heat_ratio``, Prandtl number ``prandtl`` and static
    ``pressure``. The default is air at 20 °C."""

    density: float = 1.204
    viscosity: float = 1.81e-5
    heat_ratio: float = 1.4
    prandtl: float = 0.71
    pressure: float = 101325.0

    def __post_init__(self) -> None:
        for name in ("density", "viscosity", "heat_ratio", "prandtl", "pressure"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"fluid.{name}: positive")
        if not self.heat_ratio >= 1.0:
            raise ValueError("fluid.heat_ratio: at least 1")

    @property
    def sound_speed(self) -> float:
        """The adiabatic speed of sound, ``sqrt(gamma P0 / rho0)``."""
        return float(np.sqrt(self.heat_ratio * self.pressure / self.density))

    @property
    def impedance(self) -> float:
        """The characteristic impedance ``rho0 c0``."""
        return self.density * self.sound_speed


#: Air at 20 °C and atmospheric pressure
AIR = Fluid()


@njit(cache=True, parallel=True)
def _wall_laplacian(theta, fluid, out):  # pragma: no cover
    """``out = sum over the six neighbours of (theta - neighbour)`` in the pores, the
    value beyond a wall the mirror ``-theta`` (zero on the wall, midway)."""
    nx, ny, nz = fluid.shape
    for x in prange(nx):
        xm, xp = (x - 1) % nx, (x + 1) % nx
        for y in range(ny):
            ym, yp = (y - 1) % ny, (y + 1) % ny
            for z in range(nz):
                if not fluid[x, y, z]:
                    out[x, y, z] = 0.0
                    continue
                zm, zp = (z - 1) % nz, (z + 1) % nz
                t = theta[x, y, z]
                s = 0.0
                s += t - theta[xm, y, z] if fluid[xm, y, z] else 2.0 * t
                s += t - theta[xp, y, z] if fluid[xp, y, z] else 2.0 * t
                s += t - theta[x, ym, z] if fluid[x, ym, z] else 2.0 * t
                s += t - theta[x, yp, z] if fluid[x, yp, z] else 2.0 * t
                s += t - theta[x, y, zm] if fluid[x, y, zm] else 2.0 * t
                s += t - theta[x, y, zp] if fluid[x, y, zp] else 2.0 * t
                out[x, y, z] = s


def _walls(fluid: np.ndarray) -> np.ndarray:
    """The number of faces of each voxel of the pores that are walls (0 in the solid)."""
    count = np.zeros(fluid.shape)
    for axis in range(3):
        if fluid.shape[axis] == 1:
            continue  # a planar image: its own neighbour along that axis
        for shift in (1, -1):
            count += ~np.roll(fluid, shift, axis=axis)
    return np.where(fluid, count, 0.0)


def _pores(image: VoxelImage, materials, pores) -> tuple[np.ndarray, float]:
    """The mask of the pores of an image of cubic voxels (the cell of a periodic medium),
    and their size."""
    fluid = np.ascontiguousarray(pore_mask(image, materials, pores))
    spacing = np.asarray(image.spacing, dtype=float)
    if not np.allclose(spacing, spacing[0], rtol=1e-9):
        raise ValueError(f"acoustics: cubic voxels, got the spacing {tuple(spacing)}")
    return fluid, float(spacing[0])


def thermal_permeability(
    image: VoxelImage, materials=None, *, pores=None, tol: float = 1e-8, maxiter: int | None = None
) -> float:
    """The static thermal permeability ``k0'`` of the pores of a periodic image (the void
    phases of ``materials``, or the phases ``pores``): the mean over the whole image of
    the solution of ``lap(theta) = -1`` in the pores with ``theta = 0`` on their walls
    (finite differences on the voxels, the walls midway between them, second order;
    conjugate gradients). In the squared unit of the spacing. It is the permeability of the flow
    along a pore of constant section (a slit of width ``H``: ``H^2 / 12``; a tube of radius
    ``R``: ``R^2 / 8``), and the mean survival time of a diffusing species that the walls
    absorb, times its diffusivity and the porosity."""
    fluid, h = _pores(image, materials, pores)
    if not fluid.any():
        return 0.0
    walls = _walls(fluid)
    if not walls.any():
        raise ValueError("thermal permeability: pores without a wall")
    # the diagonal of the operator: 1 per neighbour in the pores, 2 per wall
    diagonal = np.zeros(fluid.shape)
    for axis in range(3):
        if fluid.shape[axis] > 1:
            diagonal += 2.0
    diagonal = np.where(fluid, diagonal + walls, 1.0)
    rhs = fluid.astype(float)
    theta = np.zeros(fluid.shape)
    r = rhs.copy()
    z = r / diagonal
    p = z.copy()
    rz = float(np.vdot(r, z))
    norm = float(np.linalg.norm(rhs))
    ap = np.empty(fluid.shape)
    limit = int(maxiter) if maxiter else 20 * max(fluid.shape) + 2000
    for _ in range(limit):
        checkpoint()
        _wall_laplacian(p, fluid, ap)
        alpha = rz / float(np.vdot(p, ap))
        theta += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= tol * norm:
            break
        z = r / diagonal
        rz_new = float(np.vdot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    # the mirror of a parabola leaves theta = 1 / 8 on a plane wall instead of zero: that
    # constant is taken out of the pores
    return float((theta.mean() - fluid.mean() / 8.0) * h * h)


def _distance(mask: np.ndarray) -> np.ndarray:
    """The distance (in voxels) of the centre of each voxel of ``mask`` to the nearest
    centre outside it, on the periodic image (zero outside)."""
    from scipy import ndimage

    pad = [(3, 3) if n > 1 else (0, 0) for n in mask.shape]
    distance = ndimage.distance_transform_edt(np.pad(mask, pad, mode="wrap"))
    inner = tuple(slice(3, -3) if n > 1 else slice(None) for n in mask.shape)
    return distance[inner]


def _potential_flow(image: VoxelImage, fluid: np.ndarray, tol: float):
    """The tortuosity and the viscous characteristic length along each axis, and the
    area of the walls per unit volume: the conduction of the pore fluid between
    insulating walls.

    The viscous length is ``2 int_V E^2 dV / int_S E^2 dS``; the integral over the walls
    is the rate at which the conductivity ``s*`` falls when the walls move into the
    pores, ``d ln s* / d delta = -2 / Lambda`` (Johnson, Koplik & Schwartz 1986), which
    stairs of voxels allow to measure where they do not allow a surface integral: the
    pores are dilated and eroded by one voxel (the voxels within reach of the other
    phase), the mean displacement of the walls between the two is their change of
    volume over the area of the walls, and ``Lambda = 2 delta / ln(s*+ / s*-)``. If the
    erosion closes the pores along an axis, the dilation alone is used."""
    from morphogen.analysis import specific_surface
    from morphogen.homogenization.apparent import make_problem

    mats = {1: Material(conductivity=1.0), 0: Material(void=True)}

    def conductivities(mask):
        binary = VoxelImage(mask.astype(np.uint8), image.spacing, periodic=True)
        if not mask.any():
            return np.zeros(3), binary
        problem = make_problem(binary, mats, "thermal", tol=tol)
        out = np.zeros(3)
        for axis in range(3):
            if mask.shape[axis] == 1:  # a planar image: a uniform field along its axis
                out[axis] = float(mask.mean())
                continue
            unit = np.zeros(3)
            unit[axis] = 1.0
            out[axis] = float(-problem.solve(Loading.gradient(unit)).stress[axis])
        return out, binary

    porosity = float(fluid.mean())
    sigma, binary = conductivities(fluid)
    surface = float(specific_surface(binary, 1))  # walls per unit volume (Crofton)
    tortuosity, length = np.ones(3), np.full(3, np.inf)
    if not surface > 0.0:  # no wall: a fluid alone
        return tortuosity, length, surface
    dilated = fluid | (_distance(~fluid) <= 1.0)
    eroded = fluid & (_distance(fluid) > 1.5)
    plus, _ = conductivities(dilated)
    minus, _ = conductivities(eroded)
    for axis in range(3):
        if not sigma[axis] > 1e-12 * porosity:  # no path along this axis
            tortuosity[axis], length[axis] = np.inf, 0.0
            continue
        tortuosity[axis] = porosity / sigma[axis]
        if fluid.shape[axis] == 1:
            length[axis] = 2.0 * porosity / surface
        elif minus[axis] > 1e-3 * sigma[axis]:
            shift = (float(dilated.mean()) - float(eroded.mean())) / surface
            length[axis] = 2.0 * shift / np.log(plus[axis] / minus[axis])
        else:  # the erosion closes the pores
            shift = (float(dilated.mean()) - porosity) / surface
            length[axis] = 2.0 * shift / np.log(plus[axis] / sigma[axis])
    return tortuosity, length, surface


def acoustic_parameters(
    image: VoxelImage,
    materials=None,
    *,
    pores=None,
    tol: float = 1e-5,
    thermal: bool = True,
    **flow_options,
) -> dict:
    """The parameters of the equivalent fluid of a porous image (see the module): the
    pores are the void phases of ``materials``, or the phases ``pores``; the frame is
    rigid and motionless. Periodic images of cubic voxels.

    Returns the ``porosity``; the static viscous ``permeability_tensor`` (3 x 3), its
    diagonal ``permeability1`` ... ``3`` and their mean ``permeability``; the
    ``tortuosity1`` ... ``3`` along the axes and their mean ``tortuosity``; the viscous
    characteristic lengths ``viscous_length1`` ... ``3`` and their mean
    ``viscous_length``; the ``thermal_length`` ``2 V / S``; the ``thermal_permeability``
    (``thermal=False``: left out); the ``specific_surface`` of the walls (per unit volume
    of the image). Lengths in the unit of the spacing, permeabilities in its square: an
    image in metres gives SI values. ``tol``: the tolerance of the flows (their mean
    velocity) and of the conduction problems; ``flow_options``: the other options of
    :func:`~morphogen.homogenization.flow.stokes_flow`."""
    fluid, _ = _pores(image, materials, pores)
    porosity = float(fluid.mean())
    if not 0.0 < porosity:
        raise ValueError("acoustics: no pore in the image")
    # the means: over the axes of the image (those in its plane for a planar one)
    axes = tuple(a for a in range(3) if fluid.shape[a] > 1) or (0, 1, 2)
    flow = permeability_tensor(image, materials, pores=pores, tol=tol, **flow_options)
    tortuosity, viscous, surface = _potential_flow(image, fluid, min(tol, 1e-6))
    out = {
        "porosity": porosity,
        "permeability_tensor": flow["tensor"],
        "specific_surface": surface,
        "thermal_length": float(2.0 * porosity / surface) if surface > 0.0 else float("inf"),
    }
    diagonal = np.diag(flow["tensor"])
    for name, values in (("permeability", diagonal), ("tortuosity", tortuosity),
                         ("viscous_length", viscous)):  # fmt: skip
        out[name] = float(np.mean([values[a] for a in axes]))
        out.update({f"{name}{a + 1}": float(values[a]) for a in range(3)})
    if thermal:
        out["thermal_permeability"] = thermal_permeability(image, materials, pores=pores)
    out.update(
        {f"k{n}": float(flow["tensor"][i, j]) for (i, j), n in zip(VOIGT, VOIGT_NAMES, strict=True)}
    )
    out["steps"] = flow["steps"]
    out["error"] = flow["error"]
    return out


def along_axis(parameters: dict, axis: int | None = None) -> dict:
    """The six parameters of :func:`equivalent_fluid` from the results of
    :func:`acoustic_parameters`: those along ``axis`` (0, 1 or 2: sound that travels
    along it), or their means over the axes (an isotropic medium)."""
    suffix = "" if axis is None else str(int(axis) + 1)
    out = {
        "porosity": parameters["porosity"],
        "permeability": parameters[f"permeability{suffix}"],
        "tortuosity": parameters[f"tortuosity{suffix}"],
        "viscous_length": parameters[f"viscous_length{suffix}"],
        "thermal_length": parameters["thermal_length"],
    }
    if "thermal_permeability" in parameters:
        out["thermal_permeability"] = parameters["thermal_permeability"]
    return out


def _hertz(frequencies) -> np.ndarray:
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if f.ndim != 1 or not f.size or np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("frequencies: positive values (Hz)")
    return f


def equivalent_fluid(
    frequencies,
    *,
    porosity: float,
    permeability: float,
    tortuosity: float,
    viscous_length: float,
    thermal_length: float,
    thermal_permeability: float | None = None,
    fluid: Fluid = AIR,
) -> dict:
    """The equivalent fluid of a rigid porous frame at the ``frequencies`` (Hz), by the
    model of Johnson, Champoux, Allard and Lafarge (see the module; SI units: lengths in
    metres, permeabilities in square metres): its complex ``density`` and
    ``bulk_modulus`` (time dependence ``exp(i omega t)``), its characteristic
    ``impedance`` and ``wavenumber``, and the ``resistivity`` ``eta / k0`` (Pa s/m²).
    Without ``thermal_permeability``, that of circular pores, ``phi Lambda'^2 / 8``."""
    f = _hertz(frequencies)
    for name, value in (("porosity", porosity), ("permeability", permeability),
                        ("tortuosity", tortuosity), ("viscous_length", viscous_length),
                        ("thermal_length", thermal_length)):  # fmt: skip
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"{name}: a positive value")
    if not porosity <= 1.0 or not tortuosity >= 1.0 - 1e-9:
        raise ValueError("porosity at most 1, tortuosity at least 1")
    k0p = (
        porosity * thermal_length**2 / 8.0 if thermal_permeability is None else thermal_permeability
    )
    if not k0p > 0.0:
        raise ValueError("thermal_permeability: a positive value")
    omega = 2.0 * np.pi * f
    eta, rho0, pr = fluid.viscosity, fluid.density, fluid.prandtl
    gamma, p0 = fluid.heat_ratio, fluid.pressure
    viscous = np.sqrt(
        1.0 + 4j * tortuosity**2 * permeability**2 * rho0 * omega
        / (eta * viscous_length**2 * porosity**2)
    )  # fmt: skip
    density = (tortuosity * rho0 / porosity) * (
        1.0 + eta * porosity / (1j * omega * rho0 * tortuosity * permeability) * viscous
    )
    thermal = np.sqrt(
        1.0 + 4j * k0p**2 * rho0 * omega * pr / (eta * thermal_length**2 * porosity**2)
    )
    beta = 1.0 + eta * porosity / (1j * omega * rho0 * pr * k0p) * thermal
    bulk = (gamma * p0 / porosity) / (gamma - (gamma - 1.0) / beta)
    return {
        "frequencies": f,
        "density": density,
        "bulk_modulus": bulk,
        "impedance": np.sqrt(density * bulk),
        "wavenumber": omega * np.sqrt(density / bulk),
        "resistivity": float(eta / permeability),
    }


def _over_cavity(surface_of, f, cavity, incidence, partitioned: bool, limit,
                 fluid: Fluid) -> dict:  # fmt: skip
    """The absorption of a panel over a cavity of the fluid ``cavity`` deep on a rigid
    wall (None: on the wall), ``surface_of(behind)`` the surface impedance of the panel
    over the impedance ``behind`` it, its holes carrying the sound across it whatever the
    angle. At the angle ``theta`` the cavity is ``-i Z0 cot(k0 D)`` partitioned (locally
    reacting: a honeycomb behind the panel), ``-i (Z0 / cos theta) cot(k0 D cos theta)``
    open (the wave crossing it obliquely); the panel reflects ``(Z cos theta - Z0) / (Z cos
    theta + Z0)``. ``incidence``: an angle or ``"diffuse"`` (Paris' average up to
    ``limit``)."""
    omega = 2.0 * np.pi * f
    k0, z0 = omega / fluid.sound_speed, fluid.impedance

    def surface(theta):
        if cavity is None:
            return surface_of(np.full(f.shape, np.inf + 0j))
        c = 1.0 if partitioned else np.cos(theta)
        return surface_of(-1j * z0 / (c * np.tan(k0 * cavity * c)))

    def reflection(theta):
        z = surface(theta) * np.cos(theta)
        return (z - z0) / (z + z0)

    if isinstance(incidence, str):
        mean, angles, values = _diffuse(lambda theta: 1.0 - np.abs(reflection(theta)) ** 2,
                                        incidence, limit)  # fmt: skip
        return {"frequencies": f, "absorption": mean, "angles": angles,
                "absorption_by_angle": values}  # fmt: skip
    theta = _angle(incidence)
    return {"frequencies": f, "absorption": 1.0 - np.abs(reflection(theta)) ** 2,
            "surface_impedance": surface(theta), "reflection": reflection(theta)}  # fmt: skip


def perforated_panel(
    frequencies,
    *,
    thickness: float,
    porosity: float,
    permeability: float,
    tortuosity: float,
    viscous_length: float,
    thermal_length: float | None = None,
    cavity: float | None = None,
    incidence=0.0,
    partitioned: bool = True,
    limit: float | None = None,
    fluid: Fluid = AIR,
) -> dict:
    """The sound absorption of a perforated panel (a micro-perforated panel, a perforated
    facing) ``thickness`` thick over a cavity of the fluid ``cavity`` deep on a rigid wall
    (None: the panel on the wall), the panel a layer of the equivalent fluid of its holes
    (Atalla & Sgard 2007; :func:`equivalent_fluid`, SI units): its ``porosity`` the open
    area, its ``permeability`` that of the layer of its static flow resistance (``k0 = eta
    P t``, ``P`` its permeance for the viscosity ``eta``: the ends of the holes included),
    its ``tortuosity`` that of its inertance (``phi l / t``, ``l`` the length of its
    potential flow: the ends of the holes included), its ``viscous_length`` and
    ``thermal_length`` those of its holes (``2 A / P`` of their sections, by default the
    same) — :func:`~morphogen.homogenization.plates.panel_parameters` gives them from the
    flows through its cell. The layer's transfer matrix carries the impedance of the cavity
    to its face (its holes carry the sound across it, whatever the angle): the
    ``surface_impedance``, the ``reflection`` and the ``absorption``; the
    ``transfer_impedance`` of the panel, ``i omega rho t`` (the drop of pressure across it
    over the mean velocity through it, the fluid of its holes incompressible), tends to its
    static resistance ``eta / P`` at low frequencies and to the reactance ``i omega rho0 l``
    of its inertance at high ones.

    ``incidence``: the angle of the plane wave from the normal (radians), or ``"diffuse"``
    (Paris' average over the angles up to ``limit``, with the ``angles`` and the
    ``absorption_by_angle``); ``partitioned``: the cavity divided into cells that the wave
    does not cross along the panel (a honeycomb behind it: locally reacting, ``-i Z0
    cot(k0 D)`` at any angle), or open (``-i (Z0 / cos theta) cot(k0 D cos theta)``)."""
    if not thickness > 0.0:
        raise ValueError("thickness: positive")
    if cavity is not None and not cavity > 0.0:
        raise ValueError("cavity: a positive depth, or None (the panel on the wall)")
    medium = equivalent_fluid(frequencies, porosity=porosity, permeability=permeability,
                              tortuosity=tortuosity, viscous_length=viscous_length,
                              thermal_length=viscous_length if thermal_length is None
                              else thermal_length, fluid=fluid)  # fmt: skip
    f = medium["frequencies"]
    omega = 2.0 * np.pi * f
    k, zc = medium["wavenumber"], medium["impedance"]
    kt = k * thickness

    def surface_of(behind):
        if np.all(np.isinf(behind)):
            return -1j * zc / np.tan(kt)
        return (np.cos(kt) * behind + 1j * zc * np.sin(kt)) / (
            1j * np.sin(kt) / zc * behind + np.cos(kt))  # fmt: skip

    out = _over_cavity(surface_of, f, None if cavity is None else float(cavity), incidence,
                       partitioned, limit, fluid)  # fmt: skip
    out["transfer_impedance"] = 1j * omega * medium["density"] * thickness
    return out


def _rotation(phi: float) -> np.ndarray:
    """The matrix of the components (11, 22, 12; engineering shear) of the strains of the
    plane in the axes turned by ``phi`` (radians), ``e' = R e``."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s],
                     [-2.0 * c * s, 2.0 * c * s, c * c - s * s]])  # fmt: skip


def _stiffness(value, shape: int, name: str) -> np.ndarray:
    """An isotropic scalar or a matrix of the plane (``shape`` 3: bending, 11, 22, 12 with
    the engineering twist; 2: transverse shear)."""
    m = np.asarray(value, dtype=float)
    if m.ndim == 0:
        if not m > 0.0:
            raise ValueError(f"{name}: positive")
        if shape == 2:
            return float(m) * np.eye(2)
        nu = 0.0  # (the twist of an isotropic plate: D66 = (D11 - D12) / 2)
        return float(m) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1 - nu)]])
    if m.shape != (shape, shape) or not np.all(np.isfinite(m)):
        raise ValueError(f"{name}: a scalar or a {shape} x {shape} matrix")
    return 0.5 * (m + m.T)


def _isotropic(d) -> bool:
    """Whether a bending stiffness (3 x 3) is that of an isotropic plate."""
    return bool(np.allclose(d[0, 0], d[1, 1]) and np.allclose(d[0, 2], 0.0)
                and np.allclose(d[1, 2], 0.0)
                and np.allclose(d[2, 2], 0.5 * (d[0, 0] - d[0, 1])))  # fmt: skip


def _plate_frame(bending, shear, membrane, coupling, phi: float):
    """The bending stiffness (3 x 3) and the transverse shear stiffness (2 x 2, or None)
    of a plate in the axes of a wave along ``phi``, the membrane forces of the wave
    condensed out of a plate whose stretching and bending are coupled (``N_nn = N_nt =
    0``, ``e_tt = 0``: an infinite plate under a cylindrical wave)."""
    r = _rotation(phi)
    t = np.linalg.inv(r)  # (stresses: N' = t^T N)
    d = t.T @ bending @ t
    if coupling is not None:
        a, b = t.T @ membrane @ t, t.T @ coupling @ t
        free = [0, 2]  # (N_nn and N_nt zero, the strain e_tt zero)
        d = d - b[free].T @ np.linalg.solve(a[np.ix_(free, free)], b[free])
    if shear is None:
        return d, None
    c, s = np.cos(phi), np.sin(phi)
    q = np.array([[c, s], [-s, c]])
    return d, q @ shear @ q.T


def _dynamic_stiffness(k, omega, mass, inertia, d, f, faces=None):
    """The pressure per unit deflection, ``p / w``, of a plate (bending ``d``, transverse
    shear ``f``: Mindlin, or None: Kirchhoff) under a wave of wavenumber ``k`` along its
    first axis at the angular frequency ``omega``, its rotations solved (arrays of the
    same shape); ``faces``: the part of ``d`` that the faces bend about their own middles,
    which the shear does not soften (their rotation the slope of the panel)."""
    if f is None:  # Kirchhoff: the rotation is the slope (Rayleigh's rotary inertia)
        return d[0, 0] * k**4 - omega**2 * inertia * k**2 - omega**2 * mass
    own = 0.0
    if faces is not None:
        own, d = faces[0, 0] * k**4, d - faces
    j = 1j * k
    w2i = omega**2 * inertia
    system = np.zeros((*np.shape(k), 3, 3), dtype=complex)
    system[..., 0, 0] = -(k**2) * f[0, 0] + omega**2 * mass - own
    system[..., 0, 1] = -j * f[0, 0]
    system[..., 0, 2] = -j * f[0, 1]
    system[..., 1, 0] = j * f[0, 0]
    system[..., 1, 1] = -(k**2) * d[0, 0] - f[0, 0] + w2i
    system[..., 1, 2] = -(k**2) * d[0, 2] - f[0, 1]
    system[..., 2, 0] = j * f[1, 0]
    system[..., 2, 1] = -(k**2) * d[2, 0] - f[1, 0]
    system[..., 2, 2] = -(k**2) * d[2, 2] - f[1, 1] + w2i
    rhs = np.zeros((*np.shape(k), 3, 1), dtype=complex)
    rhs[..., 0, 0] = -1.0  # (a unit pressure)
    w = np.linalg.solve(system, rhs)[..., 0, 0]
    return 1.0 / w


def _paris_nodes(low: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The nodes and the weights of Paris' average in ``v = cos^2 theta`` over ``[low, 1]``
    (``low`` the square of the cosine of the limit; weights summing to one): ``n``
    midpoints from 0.01 (or ``low``) to 1, and down to ``1e-14`` nodes geometric in ``v``
    (the trapezoids of ``ln v``), where a heavy panel lets most of the sound through at
    grazing incidence."""
    if n < 16:
        raise ValueError("points: 16 or more")
    grazing = 1e-2
    start = max(low, grazing)
    nodes = start + (1.0 - start) * (np.arange(n) + 0.5) / n
    weights = np.full(n, (1.0 - start) / n)
    if low < grazing:
        logs = np.linspace(np.log(max(low, 1e-14)), np.log(grazing), 200)
        step = logs[1] - logs[0]
        tail = np.exp(logs)
        trapezoids = np.full(logs.size, step)
        trapezoids[[0, -1]] *= 0.5
        nodes = np.concatenate([tail, nodes])
        weights = np.concatenate([trapezoids * tail, weights])
    return nodes, weights / (1.0 - low)


def _refined(values, cosines, weights, low: float, n: int, at) -> np.ndarray:
    """Paris' average of the transmission ``values`` (frequencies x nodes of
    :func:`_paris_nodes`, the last ``n`` of them uniform), the five cells around the peak
    of each frequency (a coincidence, narrower than the cells when the panel is little
    damped) integrated again by 64 points of Gauss and Legendre (``at``: the transmission
    at angles per frequency)."""
    total = values @ weights
    uniform = np.arange(cosines.size - n, cosines.size)
    start, step = cosines[uniform[0]], cosines[uniform[1]] - cosines[uniform[0]]
    peak = np.argmax(values[:, uniform], axis=1)
    first, last = np.maximum(peak - 2, 0), np.minimum(peak + 2, uniform.size - 1)
    cells = first[:, None] + np.arange(5)[None, :]
    inside = cells <= last[:, None]
    picked = uniform[np.minimum(cells, uniform.size - 1)]
    rows = np.arange(values.shape[0])[:, None]
    coarse = np.where(inside, values[rows, picked] * weights[picked], 0.0).sum(axis=1)
    a, b = start + (first - 0.5) * step, start + (last + 0.5) * step  # (the edges of the cells)
    nodes, w = np.polynomial.legendre.leggauss(64)
    v = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * nodes[None, :]
    fine = at(np.arccos(np.sqrt(np.clip(v, 0.0, 1.0)))) @ w * 0.5 * (b - a) / (1.0 - low)
    return total - coarse + fine


def panel_transmission(frequencies, *, mass: float, bending, shear=None, inertia: float = 0.0,
                       membrane=None, coupling=None, faces=None, loss=0.01, incidence=0.0,
                       azimuth: float = 0.0, limit: float | None = None, points: int = 1000,
                       fluid: Fluid = AIR) -> dict:  # fmt: skip
    """The sound transmission of an infinite panel — a plate, a laminate, a sandwich panel
    — between two half-spaces of the fluid (SI units): its ``mass`` per unit area, its
    ``bending`` stiffness ``D`` (a scalar, or the 3 x 3 matrix of the theory of laminates:
    11, 22, 12, the engineering twist), its transverse ``shear`` stiffness ``F`` of
    Reissner and Mindlin (a scalar or 2 x 2, ``Q = F gamma``; None: rigid in shear, the
    plate of Kirchhoff), its rotary ``inertia`` per unit area (the second moment of its
    mass about its middle), and for an unsymmetric panel its ``membrane`` and ``coupling``
    stiffnesses ``A`` and ``B`` (the membrane forces of the wave condensed out); its
    ``loss`` factor on its stiffnesses (or two: on its bending and on its shear, a stiff
    sheet and a damping core). ``faces``: the part of ``D`` that the faces of a sandwich
    bend about their own middles (thick faces: ``2 E t^3 / (12 (1 - nu^2))`` for two faces
    ``t`` thick), in parallel with the rest, which the shear of the core softens: the
    panel bends as its faces alone once its core shears freely (the panes of a laminated
    glass decoupled by their interlayer).

    A plane wave at the angle ``theta`` from the normal, along the direction ``azimuth`` of
    the plane, drives the panel at the trace wavenumber ``k = k0 sin theta``: its rotations
    solved (Mindlin's plate: the bending, the shear and the rotary inertia), the pressure
    per unit deflection ``S(k, omega)`` gives its impedance ``Z = S / (i omega)`` and the
    transmission ``tau = 1 / |1 + Z cos theta / (2 rho0 c0)|^2``, its ``loss`` the
    transmission loss ``-10 log10 tau`` (dB). At normal incidence the mass law; the waves
    of bending along the panel coincide with the trace of the sound above the critical
    frequency ``c0^2 / (2 pi) sqrt(m / D)`` (``critical``, along x and y), where the panel
    lets the sound through (Cremer); a panel soft in shear bends its waves into shear waves
    of speed ``sqrt(F / m)``, which coincide with no sound slower than them (Kurtze and
    Watters' panels).

    ``incidence``: the angle from the normal (radians), or ``"diffuse"``: Paris' average
    over the angles up to ``limit`` (by default all; 78 degrees, the field incidence, is
    common) and, for an anisotropic panel, over the directions of the plane: ``points``
    angles uniform in ``cos^2 theta`` (the narrow coincidences resolved), and 200 more
    geometric toward grazing incidence, where a heavy panel lets the most sound through
    (the random incidence mass law, ``ln(1 + a^2) / a^2``, ``a = omega m / (2 rho0 c0)``)."""
    f = _hertz(frequencies)
    if not mass > 0.0:
        raise ValueError("mass: positive (per unit area)")
    if not inertia >= 0.0:
        raise ValueError("inertia: zero or positive")
    if (membrane is None) != (coupling is None):
        raise ValueError("membrane and coupling: both (an unsymmetric panel), or neither")
    given = np.asarray(loss, dtype=float).ravel()
    if given.size not in (1, 2) or not np.all(given >= 0.0):
        raise ValueError("loss: a factor, or two (bending, shear), zero or positive")
    losses = np.broadcast_to(given, (2,))
    bend_damping, shear_damping = 1.0 + 1j * losses[0], 1.0 + 1j * losses[1]
    d0 = _stiffness(bending, 3, "bending")
    f0 = None if shear is None else _stiffness(shear, 2, "shear")
    e0 = None if faces is None else _stiffness(faces, 3, "faces")
    a0 = None if membrane is None else _stiffness(membrane, 3, "membrane")
    b0 = None if coupling is None else np.asarray(coupling, dtype=float)
    if b0 is not None and b0.shape != (3, 3):
        raise ValueError("coupling: a 3 x 3 matrix")
    omega = 2.0 * np.pi * f
    k0, z0 = omega / fluid.sound_speed, fluid.impedance

    def tau(theta, phi):
        """The transmission at the angles ``theta`` (a scalar, the angles of all the
        frequencies, or an array of angles per frequency) along the direction ``phi``."""
        d, q = _plate_frame(d0, f0, a0, b0, phi)
        e = None if e0 is None else _plate_frame(e0, None, None, None, phi)[0] * bend_damping
        d, q = d * bend_damping, None if q is None else q * shear_damping
        theta = np.asarray(theta, dtype=float)
        if theta.ndim == 1:
            theta = np.broadcast_to(theta, (f.size, theta.size))
        k = k0[:, None] * np.sin(theta) if theta.ndim else k0 * np.sin(theta)
        om = omega[:, None] if theta.ndim else omega
        z = _dynamic_stiffness(k, om, float(mass), float(inertia), d, q, e) / (1j * om)
        return 1.0 / np.abs(1.0 + z * np.cos(theta) / (2.0 * z0)) ** 2

    isotropic = (_isotropic(d0) and (e0 is None or _isotropic(e0)) and b0 is None
                 and (f0 is None or (np.allclose(f0[0, 0], f0[1, 1])
                                     and np.allclose(f0[0, 1], 0.0))))  # fmt: skip
    out: dict = {"frequencies": f}
    if isinstance(incidence, str):
        if incidence != "diffuse":
            raise ValueError("incidence: an angle from the normal (radians), or 'diffuse'")
        top = 0.5 * np.pi if limit is None else float(limit)
        if not 0.0 < top <= 0.5 * np.pi:
            raise ValueError("limit: an angle in (0, π/2]")
        low = float(np.cos(top) ** 2)
        cosines, weights_v = _paris_nodes(low, int(points))
        theta = np.arccos(np.sqrt(cosines))
        if isotropic:
            phis, weights = np.array([0.0]), np.array([1.0])
        else:  # the directions of the plane (a half-turn: the other half its mirror)
            nodes, w = np.polynomial.legendre.leggauss(16)
            phis, weights = 0.5 * np.pi * (nodes + 1.0), w / w.sum()
        by_angle, mean = np.zeros((f.size, theta.size)), np.zeros(f.size)
        for phi, wt in zip(phis, weights, strict=True):
            values = tau(theta, phi)
            by_angle += wt * values
            mean += wt * _refined(values, cosines, weights_v, low, int(points),
                                  lambda t, phi=phi: tau(t, phi))  # fmt: skip

        out.update({"transmission": mean, "angles": theta, "transmission_by_angle": by_angle})
    else:
        theta = _angle(incidence)
        out["transmission"] = tau(theta, float(azimuth))
    out["loss"] = -10.0 * np.log10(out["transmission"])
    crit = []
    for phi in (0.0, 0.5 * np.pi):
        d, _ = _plate_frame(d0, None, a0, b0, phi)
        crit.append(fluid.sound_speed**2 / (2.0 * np.pi) * np.sqrt(mass / d[0, 0]))
    out["critical"] = np.array(crit)
    return out


#: The centres of the one-third octave bands of ISO 717-1, 100 Hz to 3150 Hz (exact:
#: ``1000 * 10^(n / 10)``)
THIRD_OCTAVES = 1000.0 * 10.0 ** (np.arange(-10, 6) / 10.0)
#: The reference values of the airborne sound insulation of ISO 717-1 in those bands (dB)
REFERENCE_CURVE = np.array([33, 36, 39, 42, 45, 48, 51, 52, 53, 54, 55, 56, 56, 56, 56, 56],
                           dtype=float)  # fmt: skip


def band_loss(transmission_at, *, points: int = 7) -> np.ndarray:
    """The transmission loss in the one-third octave bands of :data:`THIRD_OCTAVES` (dB):
    the transmission ``transmission_at(frequencies)`` (an array per array of frequencies)
    averaged over each band, ``points`` frequencies spread over its sixth of an octave on
    each side of its centre (the energy, not the decibels, averaged)."""
    if points < 1:
        raise ValueError("points: 1 or more")
    offsets = 2.0 ** ((np.arange(points) + 0.5) / points / 3.0 - 1.0 / 6.0)
    f = (THIRD_OCTAVES[:, None] * offsets[None, :]).ravel()
    tau = np.asarray(transmission_at(f), dtype=float).reshape(THIRD_OCTAVES.size, points)
    return -10.0 * np.log10(tau.mean(axis=1))


def weighted_reduction(loss) -> tuple[float, np.ndarray]:
    """The weighted sound reduction index ``Rw`` of ISO 717-1 from the transmission loss in
    the 16 one-third octave bands from 100 Hz to 3150 Hz (:func:`band_loss`): the
    reference curve moved by steps of 1 dB as high as the sum of its excess over the loss
    stays within 32 dB; ``Rw`` is its value at 500 Hz. Returns it with the curve moved."""
    loss = np.asarray(loss, dtype=float)
    if loss.shape != REFERENCE_CURVE.shape:
        raise ValueError("loss: the 16 one-third octave bands from 100 Hz to 3150 Hz")
    shift = np.floor(loss.min() - REFERENCE_CURVE.max()) - 1.0  # (no excess at all)
    while np.maximum(REFERENCE_CURVE + shift + 1.0 - loss, 0.0).sum() <= 32.0:
        shift += 1.0
    curve = REFERENCE_CURVE + shift
    return float(curve[7]), curve


def maa_panel(frequencies, *, thickness: float, diameter: float, porosity: float,
              cavity: float, incidence=0.0, partitioned: bool = True,
              limit: float | None = None, fluid: Fluid = AIR) -> dict:  # fmt: skip
    """Maa's micro-perforated panel (1998): round holes of ``diameter`` through a panel
    ``thickness`` thick, ``porosity`` open, over a cavity ``cavity`` deep (SI units). The
    exact oscillating flow in a tube (Crandall) and Maa's end corrections: with
    ``x = d sqrt(omega rho0 / (4 eta))``, the transfer impedance ``Z / (rho0 c) = r + i
    omega m``, ``r = 32 eta t / (phi rho0 c d^2) (sqrt(1 + x^2 / 32) + sqrt(2) x d / (32
    t))`` and ``omega m = omega t / (phi c) (1 + 1 / sqrt(9 + x^2 / 2) + 0.85 d / t)``; the
    ``absorption`` with the cavity, at the ``incidence`` and ``partitioned`` or not as in
    :func:`perforated_panel`. A reference of :func:`perforated_panel`, whose ends of the
    holes are those of their exact flows: at low frequencies Maa's resistance lacks the
    resistance of the ends (Sampson's), and its reactance takes 0.85 d for both ends
    (Rayleigh's thin hole: pi d / 4)."""
    f = _hertz(frequencies)
    omega = 2.0 * np.pi * f
    eta, rho0, c = fluid.viscosity, fluid.density, fluid.sound_speed
    d, t, phi = float(diameter), float(thickness), float(porosity)
    x = d * np.sqrt(omega * rho0 / (4.0 * eta))
    r = 32.0 * eta * t / (phi * rho0 * c * d**2) * (np.sqrt(1.0 + x**2 / 32.0)
                                                   + np.sqrt(2.0) * x * d / (32.0 * t))  # fmt: skip
    m = omega * t / (phi * c) * (1.0 + 1.0 / np.sqrt(9.0 + x**2 / 2.0) + 0.85 * d / t)
    transfer = fluid.impedance * (r + 1j * m)
    if not float(cavity) > 0.0:
        raise ValueError("cavity: a positive depth")
    out = _over_cavity(lambda behind: transfer + behind, f, float(cavity), incidence,
                       partitioned, limit, fluid)  # fmt: skip
    out["transfer_impedance"] = transfer
    return out


def pore_response(frequencies, shape: str, size: float, *, fluid: Fluid = AIR) -> dict:
    """The exact dynamic ``density`` and ``bulk_modulus`` of the fluid in straight pores
    of constant section at the ``frequencies`` (Hz): ``shape="slit"`` between two planes
    ``size`` apart, or ``"tube"`` of radius ``size`` (Zwikker & Kosten; Stinson 1991). A
    frame of such pores along the sound, of porosity ``phi``, has these divided by
    ``phi``; its parameters are ``k0 = k0' = phi size^2 / 12`` and ``Lambda = Lambda' =
    size`` (slits), ``phi size^2 / 8`` and ``size`` (tubes), with a tortuosity of 1."""
    from scipy.special import jv

    f = _hertz(frequencies)
    if not size > 0.0:
        raise ValueError("size: positive")
    omega = 2.0 * np.pi * f

    def mean_profile(q):  # the mean over the section of the response to a unit forcing
        if shape == "slit":
            s = 0.5 * size * np.sqrt(1j * q)
            return 1.0 - np.tanh(s) / s
        if shape == "tube":
            s = size * np.sqrt(-1j * q)
            return 1.0 - 2.0 * jv(1, s) / (s * jv(0, s))
        raise ValueError("shape: 'slit' or 'tube'")

    viscous = mean_profile(omega * fluid.density / fluid.viscosity)
    thermal = mean_profile(omega * fluid.density * fluid.prandtl / fluid.viscosity)
    gamma = fluid.heat_ratio
    return {
        "frequencies": f,
        "density": fluid.density / viscous,
        "bulk_modulus": gamma * fluid.pressure / (gamma - (gamma - 1.0) * thermal),
    }


def surface_absorption(impedance, incidence=0.0, *, fluid: Fluid = AIR, limit: float | None = None):
    """The absorption coefficient of a surface of normal ``impedance`` (a number or an
    array; a locally reacting surface) for a plane wave at the angle ``incidence`` from
    its normal (radians), ``1 - |(Z cos θ - Z0) / (Z cos θ + Z0)|²``, or in a diffuse
    field (``incidence="diffuse"``): Paris' average ``∫ α(θ) sin 2θ dθ`` over the angles
    up to ``limit`` (by default π/2), normalized. For a real impedance ``Z = ζ Z0`` it is
    ``8 / ζ² (1 + ζ - 1 / (1 + ζ) - 2 ln(1 + ζ))``."""
    z = np.asarray(impedance, dtype=complex) / fluid.impedance

    def at(theta):
        cosine = np.cos(theta)
        return 1.0 - np.abs((z * cosine - 1.0) / (z * cosine + 1.0)) ** 2

    if isinstance(incidence, str):
        return _diffuse(at, incidence, limit)[0]
    return at(_angle(incidence))


def _angle(incidence) -> float:
    theta = float(incidence)
    if not 0.0 <= theta < 0.5 * np.pi:
        raise ValueError("incidence: an angle from the normal in [0, π/2) (radians), or 'diffuse'")
    return theta


def _diffuse(at, incidence: str, limit):
    """Paris' average of the absorption ``at(θ)`` over the angles of a diffuse field, the
    angles of the quadrature and the absorption at each."""
    if incidence != "diffuse":
        raise ValueError("incidence: an angle from the normal (radians), or 'diffuse'")
    top = 0.5 * np.pi if limit is None else float(limit)
    if not 0.0 < top <= 0.5 * np.pi:
        raise ValueError("limit: an angle in (0, π/2]")
    nodes, weights = np.polynomial.legendre.leggauss(64)
    angles = 0.5 * top * (nodes + 1.0)
    weights = 0.5 * top * weights * np.sin(2.0 * angles)
    values = np.array([at(theta) for theta in angles])
    return np.tensordot(weights, values, axes=1) / weights.sum(), angles, values


def absorption(
    frequencies,
    thickness: float,
    *,
    incidence=0.0,
    transverse: dict | None = None,
    limit: float | None = None,
    fluid: Fluid = AIR,
    **parameters,
) -> dict:
    """The sound absorption of a layer of ``thickness`` (m) of a rigid porous frame on a
    rigid wall, at the ``frequencies`` (Hz): its ``absorption`` coefficient,
    ``surface_impedance`` and ``reflection`` coefficient, with the equivalent fluid of
    :func:`equivalent_fluid` (its ``parameters``: those of :func:`along_axis` across the
    layer).

    ``incidence``: the angle of the plane wave from the normal of the layer (radians; 0
    by default), or ``"diffuse"``: the absorption in a diffuse field, Paris' average of
    the absorption over the angles up to ``limit`` (by default π/2; ``absorption`` is
    then that average, with the ``angles`` of the quadrature and the
    ``absorption_by_angle``). The wave is refracted in the layer: with the wavenumber
    ``k0 sin θ`` along it, ``k_x² = ρ_n (ω² / K - k0² sin²θ / ρ_t)`` across it and ``Z_s =
    -i ω ρ_n / (k_x tan(k_x d))``. ``transverse``: the parameters along the layer of an
    anisotropic frame (those of :func:`along_axis` for an axis in its plane: its density
    ``ρ_t`` there differs from ``ρ_n`` across it; fibres, layered pores), by default
    those across it (an isotropic frame)."""
    if not thickness > 0.0:
        raise ValueError("thickness: positive")
    medium = equivalent_fluid(frequencies, fluid=fluid, **parameters)
    omega = 2.0 * np.pi * medium["frequencies"]
    density, bulk = medium["density"], medium["bulk_modulus"]
    along = density
    if transverse is not None:
        along = equivalent_fluid(frequencies, fluid=fluid, **transverse)["density"]

    def surface(theta):
        slip = (omega / fluid.sound_speed * np.sin(theta)) ** 2
        across = np.sqrt(density * (omega**2 / bulk - slip / along))
        return -1j * omega * density / (across * np.tan(across * thickness))

    def reflection(theta):
        z = surface(theta) * np.cos(theta)
        return (z - fluid.impedance) / (z + fluid.impedance)

    if isinstance(incidence, str):
        mean, angles, values = _diffuse(
            lambda theta: 1.0 - np.abs(reflection(theta)) ** 2, incidence, limit
        )
        return {
            "frequencies": medium["frequencies"],
            "absorption": mean,
            "angles": angles,
            "absorption_by_angle": values,
        }
    theta = _angle(incidence)
    return {
        "frequencies": medium["frequencies"],
        "absorption": 1.0 - np.abs(reflection(theta)) ** 2,
        "surface_impedance": surface(theta),
        "reflection": reflection(theta),
    }
