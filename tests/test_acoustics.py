"""Acoustics of porous media: the parameters of the equivalent fluid of a rigid frame and
the absorption of a layer.

References: the thermal permeability of slits and tubes (the Poisson problem in closed
form) and of the flow along cylinders; the tortuosity and the viscous length of arrays of
cylinders and of spheres (Rayleigh's and Maxwell's dipole fields: ``1 + c`` and ``(1 + c)
/ 2`` of the thermal length; ``1 + c / 2`` and ``2 (1 + c / 2) / 3``); the model of
Johnson, Champoux, Allard and Lafarge against the exact responses of slits and of tubes
(Zwikker & Kosten, Stinson), its limits at low and high frequencies, and the absorption
of a thick layer.
"""

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import (
    VOID,
    Material,
    absorption,
    acoustic_parameters,
    equivalent_fluid,
    homogenize,
    permeability_tensor,
)
from morphogen.homogenization.acoustics import (
    AIR,
    PARAMETERS,
    REFERENCE_CURVE,
    THIRD_OCTAVES,
    Fluid,
    along_axis,
    band_loss,
    maa_panel,
    panel_transmission,
    perforated_panel,
    pore_response,
    thermal_permeability,
    weighted_reduction,
)

SOLID = Material(young=1.0, poisson=0.3)


def cylinders(n, fraction):
    x = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    data = (X**2 + Y**2 < fraction / np.pi).astype(np.uint8)[:, :, None]
    return mg.VoxelImage(data, 1.0 / n, periodic=True)


def spheres(n, fraction):
    radius = (3 * fraction / (4 * np.pi)) ** (1 / 3)
    x = (np.arange(n) + 0.5) / n - 0.5
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return mg.VoxelImage((X**2 + Y**2 + Z**2 < radius**2).astype(np.uint8), 1.0 / n, periodic=True)


def test_thermal_permeability_of_slits_and_tubes():
    """``lap(theta) = -1`` with ``theta = 0`` on the walls: the parabola of a slit (its
    mean at the nodes, as the flow of the lattice Boltzmann method) and ``R^2 / 8`` in a
    tube drawn in voxels."""
    n, width = 18, 16
    data = np.ones((1, n, 1), np.uint8)
    data[0, :width, 0] = 0
    slit = mg.VoxelImage(data, 0.5, periodic=True)
    exact = 0.25 * (width / n) * (width**2 / 12 + 1 / 24)
    assert thermal_permeability(slit, pores=0) == pytest.approx(exact, rel=1e-9)
    assert thermal_permeability(slit, {0: VOID, 1: SOLID}) == pytest.approx(exact, rel=1e-9)
    m = 48
    x = (np.arange(m) + 0.5) / m - 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    solid = (X**2 + Y**2 >= 0.35**2).astype(np.uint8)[:, :, None]
    tube = mg.VoxelImage(solid, 1.0 / m, periodic=True)
    porosity = 1.0 - tube.data.mean()
    assert thermal_permeability(tube, pores=0) == pytest.approx(
        porosity * (porosity / np.pi) / 8, rel=0.03
    )
    solid = mg.VoxelImage(np.ones((2, 2, 2), np.uint8), 1.0, periodic=True)
    assert thermal_permeability(solid, pores=0) == 0.0
    with pytest.raises(ValueError, match="without a wall"):
        thermal_permeability(solid, pores=1)


def test_parameters_of_a_square_array_of_cylinders():
    """Across the cylinders, Rayleigh's field: a tortuosity ``1 + c`` and a viscous length
    ``(1 + c) / 2`` of the thermal one (twice the volume of the pores over the area of
    their walls); along them a uniform field, and the flow of the Poisson problem."""
    image = cylinders(48, 0.1)
    c = float(image.data.mean())
    radius = np.sqrt(c / np.pi)
    out = acoustic_parameters(image, {0: VOID, 1: SOLID}, tol=1e-5)
    assert set(PARAMETERS) <= set(out)
    assert out["porosity"] == pytest.approx(1 - c)
    assert out["thermal_length"] == pytest.approx((1 - c) / (np.pi * radius), rel=0.03)
    assert out["specific_surface"] == pytest.approx(2 * np.pi * radius, rel=0.03)
    for axis in (1, 2):
        assert out[f"tortuosity{axis}"] == pytest.approx(1 + c, rel=0.01)
        ratio = out[f"viscous_length{axis}"] / out["thermal_length"]
        assert ratio == pytest.approx((1 + c) / 2, rel=0.03)
    assert out["tortuosity3"] == 1.0
    assert out["viscous_length3"] == pytest.approx(out["thermal_length"], rel=1e-12)
    assert out["tortuosity"] == pytest.approx(out["tortuosity1"])  # the means: in the plane
    # the flow along the cylinders is the Poisson problem of the thermal permeability
    assert out["thermal_permeability"] == pytest.approx(out["permeability3"], rel=5e-3)
    assert out["thermal_permeability"] > out["permeability1"]
    flow = permeability_tensor(image, pores=0, tol=1e-5)
    assert np.allclose(out["permeability_tensor"], flow["tensor"], rtol=1e-6, atol=1e-12)
    # the six parameters of the model, along an axis or their means
    assert along_axis(out, 2)["permeability"] == out["permeability3"]
    assert along_axis(out)["tortuosity"] == out["tortuosity"]
    assert set(along_axis(out)) == {"porosity", "permeability", "tortuosity", "viscous_length",
                                    "thermal_length", "thermal_permeability"}  # fmt: skip


def test_parameters_of_a_simple_cubic_array_of_spheres():
    """Maxwell's field around spheres: a tortuosity ``1 + c / 2`` and a viscous length
    ``2 (1 + c / 2) / 3`` of the thermal one, the same along the three axes."""
    image = spheres(32, 0.1)
    c = float(image.data.mean())
    out = acoustic_parameters(image, pores=0, tol=1e-4, thermal=False)
    assert "thermal_permeability" not in out
    assert out["tortuosity"] == pytest.approx(1 + c / 2, rel=0.01)
    assert out["viscous_length"] / out["thermal_length"] == pytest.approx(
        2 * (1 + c / 2) / 3, rel=0.04
    )
    radius = (3 * c / (4 * np.pi)) ** (1 / 3)
    assert out["thermal_length"] == pytest.approx(2 * (1 - c) / (4 * np.pi * radius**2), rel=0.04)
    for name in ("tortuosity", "viscous_length", "permeability"):
        values = [out[f"{name}{i}"] for i in (1, 2, 3)]
        assert np.ptp(values) < 1e-3 * np.mean(values)
    assert out["permeability"] > 0.0


def test_closed_and_narrow_pores():
    """Pores closed along an axis: no path, an infinite tortuosity; pores that an erosion
    of one voxel would close keep a viscous length (their dilation alone)."""
    data = np.ones((12, 12, 1), np.uint8)
    data[:, 4:7, 0] = 0  # a slit of three voxels along x
    out = acoustic_parameters(mg.VoxelImage(data, 1.0, periodic=True), pores=0)
    assert out["tortuosity1"] == 1.0 and np.isinf(out["tortuosity2"])
    assert out["viscous_length2"] == 0.0 and out["permeability2"] == 0.0
    assert out["viscous_length1"] == pytest.approx(3.0, rel=0.35)  # the width of the slit
    # (walls along the lattice: the worst case of the 13 directions of the area estimate)
    assert out["thermal_length"] == pytest.approx(3.0, rel=0.1)
    with pytest.raises(ValueError, match="no pore"):
        acoustic_parameters(mg.VoxelImage(data, 1.0, periodic=True), pores=5)
    for spacing in ((1.0, 2.0, 1.0), (1e-6, 1.01e-6, 1e-6)):  # (in metres: one edge 10 nm longer)
        with pytest.raises(ValueError, match="cubic voxels"):
            acoustic_parameters(mg.VoxelImage(data, spacing, periodic=True), pores=0)


@pytest.mark.parametrize("shape,size,factor,tolerance", [("slit", 2e-4, 12.0, 0.03),
                                                         ("tube", 1e-4, 8.0, 0.06)])  # fmt: skip
def test_the_equivalent_fluid_against_exact_pores(shape, size, factor, tolerance):
    """Slits ``size`` wide and tubes of radius ``size``: ``k0 = k0' = size^2 / 12`` (or
    ``/ 8``), ``Lambda = Lambda' = size``, no tortuosity; the model follows their exact
    density and bulk modulus over three decades of frequency."""
    f = np.logspace(1, 4.3, 60)
    exact = pore_response(f, shape, size)
    parameters = {"porosity": 1.0, "permeability": size**2 / factor, "tortuosity": 1.0,
                  "viscous_length": size, "thermal_length": size}  # fmt: skip
    model = equivalent_fluid(f, thermal_permeability=size**2 / factor, **parameters)
    assert np.abs(model["density"] / exact["density"] - 1).max() < tolerance
    assert np.abs(model["bulk_modulus"] / exact["bulk_modulus"] - 1).max() < 0.02
    # without the thermal permeability: that of circular pores (exact for the tubes)
    plain = equivalent_fluid(f, **parameters)
    error = np.abs(plain["bulk_modulus"] / exact["bulk_modulus"] - 1).max()
    assert error < (0.02 if shape == "tube" else 0.06)
    assert model["resistivity"] == pytest.approx(AIR.viscosity * factor / size**2)
    # Darcy's law and an isothermal gas at low frequencies, the fluid itself at high ones
    low = equivalent_fluid([0.01], thermal_permeability=size**2 / factor, **parameters)
    omega = 2 * np.pi * 0.01
    assert low["density"][0] * 1j * omega / low["resistivity"] == pytest.approx(1.0, abs=1e-3)
    assert low["bulk_modulus"][0] == pytest.approx(AIR.pressure, rel=1e-4)
    high = equivalent_fluid([1e10], thermal_permeability=size**2 / factor, **parameters)
    assert high["density"][0] == pytest.approx(AIR.density, rel=1e-3)
    assert high["bulk_modulus"][0] == pytest.approx(AIR.heat_ratio * AIR.pressure, rel=1e-3)
    assert high["wavenumber"][0].real == pytest.approx(2 * np.pi * 1e10 / AIR.sound_speed, rel=1e-3)


def test_a_micro_perforated_panel():
    """A micro-perforated panel (holes of 0.4 mm through 0.4 mm, 1 % open) over 50 mm of
    air, as a layer of the equivalent fluid of its holes: its transfer impedance its static
    resistance ``eta t / k0`` at low frequencies and the reactance of its tortuosity
    ``omega rho0 alpha t / phi`` at high ones; on the wall, the layer of its equivalent
    fluid; with the parameters of straight round holes and Maa's ends (``k0 = phi r^2 / 8``,
    ``alpha = 1 + 0.85 d / t``, ``Lambda = r``), its first peak of absorption that of Maa's
    model within 0.02, at a frequency within 10 % (725 and 775 Hz: the two models of the
    oscillating flow in the holes)."""
    d, t, phi, depth = 0.4e-3, 0.4e-3, 0.01, 0.05
    r = d / 2
    params = {"thickness": t, "porosity": phi, "permeability": phi * r**2 / 8,
              "tortuosity": 1 + 0.85 * d / t, "viscous_length": r}  # fmt: skip
    low = perforated_panel([0.01], cavity=depth, **params)["transfer_impedance"][0]
    assert low.real == pytest.approx(AIR.viscosity * t / params["permeability"], rel=1e-6)
    high = perforated_panel([1e8], cavity=depth, **params)["transfer_impedance"][0]
    omega = 2 * np.pi * 1e8
    assert high.imag / omega == pytest.approx(AIR.density * params["tortuosity"] * t / phi,
                                              rel=2e-3)  # fmt: skip
    f = np.arange(100.0, 1500.0, 5.0)
    wall = perforated_panel(f, **params)
    medium = equivalent_fluid(f, porosity=phi, permeability=params["permeability"],
                              tortuosity=params["tortuosity"], viscous_length=r,
                              thermal_length=r)  # fmt: skip
    layer = -1j * medium["impedance"] / np.tan(medium["wavenumber"] * t)
    assert wall["surface_impedance"] == pytest.approx(layer, rel=1e-12)
    panel = perforated_panel(f, cavity=depth, **params)["absorption"]
    maa = maa_panel(f, thickness=t, diameter=d, porosity=phi, cavity=depth)["absorption"]
    assert panel.max() == pytest.approx(maa.max(), abs=0.02) and 0.8 < maa.max() < 0.95
    assert f[np.argmax(panel)] == pytest.approx(f[np.argmax(maa)], rel=0.1)
    with pytest.raises(ValueError, match="cavity"):
        perforated_panel(f, cavity=-1.0, **params)


def test_a_micro_perforated_panel_at_oblique_incidence():
    """The same panel at an angle: over a partitioned cavity (locally reacting), the
    absorption of its normal surface impedance seen at the angle, ``1 - |(Z cos t - Z0) /
    (Z cos t + Z0)|^2``, its peak lower at the same frequency; over an open cavity, crossed
    obliquely, its resonance rising as the cavity shortens to ``D cos t`` (1.44 and 2.08
    times higher at 45 and 60 degrees, the mass of the holes unchanged: within 5 % of ``1 /
    cos t``); in a diffuse field (Paris), between the least and the largest absorption of
    its angles, its peak that of Maa's model within 0.02."""
    d, t, phi, depth = 0.4e-3, 0.4e-3, 0.01, 0.05
    params = {"thickness": t, "porosity": phi, "permeability": phi * (d / 2) ** 2 / 8,
              "tortuosity": 1 + 0.85 * d / t, "viscous_length": d / 2}  # fmt: skip
    f = np.arange(100.0, 2500.0, 5.0)
    normal = perforated_panel(f, cavity=depth, **params)
    at = perforated_panel(f, cavity=depth, incidence=np.pi / 4, **params)
    z = normal["surface_impedance"] * np.cos(np.pi / 4) / AIR.impedance
    assert at["absorption"] == pytest.approx(1 - np.abs((z - 1) / (z + 1)) ** 2, rel=1e-12)
    assert at["absorption"].max() < normal["absorption"].max()
    peak = f[np.argmax(normal["absorption"])]
    for angle in (np.pi / 4, np.pi / 3):
        crossed = perforated_panel(f, cavity=depth, incidence=angle, partitioned=False, **params)
        rise = f[np.argmax(crossed["absorption"])] / peak
        assert rise == pytest.approx(1 / np.cos(angle), rel=0.05)
    diffuse = perforated_panel(f, cavity=depth, incidence="diffuse", **params)
    by_angle = diffuse["absorption_by_angle"]
    assert np.all(by_angle.min(axis=0) <= diffuse["absorption"] + 1e-12)
    assert np.all(diffuse["absorption"] <= by_angle.max(axis=0) + 1e-12)
    maa = maa_panel(f, thickness=t, diameter=d, porosity=phi, cavity=depth, incidence="diffuse")
    assert diffuse["absorption"].max() == pytest.approx(maa["absorption"].max(), abs=0.02)
    with pytest.raises(ValueError, match="incidence"):
        perforated_panel(f, cavity=depth, incidence=2.0, **params)


def test_absorption_at_oblique_incidence_and_in_a_diffuse_field():
    """A wave at an angle is refracted in the layer: a layer of air itself on a wall has
    the impedance ``-i Z0 cot(k0 d cos θ) / cos θ`` and absorbs nothing; a frame so
    resistive that the sound in it travels across the layer reacts locally: the
    absorption of its normal impedance at that angle; a diffuse field: Paris' average,
    in closed form for a real impedance; an anisotropic frame."""
    from morphogen.homogenization.acoustics import surface_absorption

    f = np.array([250.0, 1000.0, 4000.0])
    theta, d = np.radians(50.0), 0.04
    # air in wide straight pores of porosity 1: the equivalent fluid is air
    air = {"porosity": 1.0, "permeability": 1.0, "tortuosity": 1.0, "viscous_length": 1.0,
           "thermal_length": 1.0}  # fmt: skip
    gap = absorption(f, d, incidence=theta, **air)
    k0 = 2 * np.pi * f / AIR.sound_speed
    exact = -1j * AIR.impedance / (np.cos(theta) * np.tan(k0 * d * np.cos(theta)))
    assert gap["surface_impedance"] == pytest.approx(exact, rel=2e-3)
    assert np.all(np.abs(gap["absorption"]) < 2e-3)
    # normal incidence: as before
    foam = {"porosity": 0.95, "permeability": AIR.viscosity / 10000.0, "tortuosity": 1.05,
            "viscous_length": 100e-6, "thermal_length": 200e-6}  # fmt: skip
    normal = absorption(f, 0.05, **foam)
    assert absorption(f, 0.05, incidence=0.0, **foam)["absorption"] == pytest.approx(
        normal["absorption"], rel=1e-14
    )
    # a dense frame: the wave in it across the layer, the surface reacts locally
    dense = {**foam, "permeability": AIR.viscosity / 2e6}
    local = absorption(f, 0.05, **dense)["surface_impedance"]
    oblique = absorption(f, 0.05, incidence=theta, **dense)
    assert oblique["surface_impedance"] == pytest.approx(local, rel=0.01)
    assert oblique["absorption"] == pytest.approx(surface_absorption(local, theta), rel=0.01)
    assert not np.allclose(oblique["absorption"], absorption(f, 0.05, **dense)["absorption"])
    # the light foam refracts less: its impedance changes with the angle
    light = absorption(f, 0.05, incidence=theta, **foam)
    assert np.abs(light["surface_impedance"] / normal["surface_impedance"] - 1).max() > 0.03
    # a diffuse field: Paris' closed form for real impedances
    for zeta in (0.5, 1.0, 1.567, 4.0):
        paris = 8 / zeta**2 * (1 + zeta - 1 / (1 + zeta) - 2 * np.log(1 + zeta))
        assert surface_absorption(zeta * AIR.impedance, "diffuse") == pytest.approx(paris, rel=1e-9)
    assert surface_absorption(1.567 * AIR.impedance, "diffuse") == pytest.approx(0.951, abs=1e-3)
    diffuse = absorption(f, 0.05, incidence="diffuse", **foam)
    assert diffuse["absorption_by_angle"].shape == (64, 3) and len(diffuse["angles"]) == 64
    angles = np.radians([15.0, 45.0, 75.0])
    by_angle = np.array([absorption(f, 0.05, incidence=t, **foam)["absorption"] for t in angles])
    assert np.all(diffuse["absorption"] > by_angle.min(axis=0))
    assert np.all(diffuse["absorption"] < by_angle.max(axis=0))
    limited = absorption(f, 0.05, incidence="diffuse", limit=np.radians(78.0), **foam)
    assert not np.allclose(limited["absorption"], diffuse["absorption"])
    assert absorption(f, 0.05, incidence="diffuse", **dense)["absorption"] == pytest.approx(
        surface_absorption(local, "diffuse"), rel=0.01
    )
    # an anisotropic frame: easier along the layer, the wave refracts more
    easy = {**foam, "permeability": 10 * foam["permeability"], "tortuosity": 1.0}
    anisotropic = absorption(f, 0.05, incidence=theta, transverse=easy, **foam)
    assert not np.allclose(anisotropic["absorption"], light["absorption"], rtol=1e-3)
    assert absorption(f, 0.05, transverse=easy, **foam)["absorption"] == pytest.approx(
        normal["absorption"], rel=1e-12
    )  # at normal incidence the frame along the layer does not matter
    for bad, match in (({"incidence": 2.0}, "incidence"), ({"incidence": "random"}, "incidence"),
                       ({"incidence": "diffuse", "limit": 3.0}, "limit")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            absorption(f, 0.05, **foam, **bad)


def test_absorption_of_a_layer():
    foam = {"porosity": 0.95, "permeability": AIR.viscosity / 10000.0, "tortuosity": 1.05,
            "viscous_length": 100e-6, "thermal_length": 200e-6}  # fmt: skip
    f = np.array([125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
    layer = absorption(f, 0.05, **foam)
    alpha = layer["absorption"]
    assert np.all((alpha > 0.0) & (alpha < 1.0)) and alpha[0] < 0.15 < 0.8 < alpha[-1]
    assert np.all(np.diff(alpha[:4]) > 0.0)  # it rises up to the first quarter wavelength
    assert np.allclose(1 - np.abs(layer["reflection"]) ** 2, alpha)
    # a thick layer absorbs as a half space of the equivalent fluid
    medium = equivalent_fluid(f, **foam)
    half = (
        1
        - np.abs((medium["impedance"] - AIR.impedance) / (medium["impedance"] + AIR.impedance)) ** 2
    )
    assert np.allclose(absorption(f, 50.0, **foam)["absorption"], half, rtol=1e-6)
    # a thin layer absorbs nothing, a denser gas changes the answer
    assert absorption([100.0], 1e-5, **foam)["absorption"][0] < 1e-3
    heavy = Fluid(density=5.0, viscosity=1.5e-5, heat_ratio=1.1, prandtl=0.8)
    assert heavy.sound_speed == pytest.approx(np.sqrt(1.1 * 101325.0 / 5.0))
    assert absorption(f, 0.05, fluid=heavy, **foam)["absorption"][2] != pytest.approx(alpha[2])
    assert AIR.sound_speed == pytest.approx(343.2, rel=1e-3)
    for bad, match in (
        ({"frequencies": [-1.0]}, "frequencies"),
        ({"porosity": 1.5}, "porosity"),
        ({"tortuosity": 0.5}, "tortuosity"),
        ({"viscous_length": 0.0}, "viscous_length"),
        ({"thermal_permeability": -1.0}, "thermal_permeability"),
    ):
        arguments = {"frequencies": f, **foam, **bad}
        with pytest.raises(ValueError, match=match):
            equivalent_fluid(arguments.pop("frequencies"), **arguments)
    with pytest.raises(ValueError, match="thickness"):
        absorption(f, 0.0, **foam)
    with pytest.raises(ValueError, match="shape"):
        pore_response(f, "square", 1e-4)
    with pytest.raises(ValueError, match="viscosity"):
        Fluid(viscosity=0.0)


def test_acoustics_in_homogenize_and_configurations(tmp_path, capsys):
    import json

    import yaml

    from morphogen import cli, pipeline
    from morphogen.config import ConfigError, load_config

    image = cylinders(24, 0.2)
    out = homogenize(image, {0: VOID, 1: SOLID}, properties=["acoustic", "hydraulic_permeability"])
    res, flow = out["acoustic.periodic"], out["hydraulic_permeability.periodic"]
    assert np.allclose(flow["tensor"], res["permeability_tensor"]) and flow["mean"] > 0.0
    assert res["tortuosity1"] == pytest.approx(1.2, rel=0.03)
    # the absorption of 3 cm of these fibres of 20 micrometres at 2 kHz, sound across them
    radius = np.sqrt(image.data.mean() / np.pi)
    scale = 10e-6 / radius  # metres per unit of the image
    si = {**along_axis(res, 0)}
    for name, power in (("permeability", 2), ("viscous_length", 1), ("thermal_length", 1),
                        ("thermal_permeability", 2)):  # fmt: skip
        si[name] *= scale**power
    # (a dense mat: its resistance, 18 kPa s/m, far above the impedance of air, reflects)
    alpha = absorption([2000.0], 0.03, **si)["absorption"][0]
    assert equivalent_fluid([2000.0], **si)["resistivity"] * 0.03 > 10 * AIR.impedance
    assert 0.2 < alpha < 0.6
    data = {
        "model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.3},
        "domain": {"periodic": True},
        "seed": 4,
        "voxels": {"voxel_size": 0.25},
        "homogenization": {"method": "fft",
                           "materials": {0: "void", 1: {"young": 1, "poisson": 0.3}},
                           "properties": ["acoustic"], "tolerance": 1e-4},
        "rve": {"sizes": [4.0, 5.0], "realizations": [2, 2], "bootstrap": 0,
                "properties": ["acoustic.tortuosity", "acoustic.permeability",
                               "acoustic.viscous_length.periodic", "acoustic.thermal_length"]},
        "outputs": {"directory": str(tmp_path / "out"), "name": "bed"},
    }  # fmt: skip
    outdir = pipeline.run(load_config(data))
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    rows = pipeline.read_rows(outdir / "results.csv")
    for row in rows:  # the viscous length below the thermal one, the tortuosity above 1
        assert (
            0.0 < row["acoustic.periodic.viscous_length"] < row["acoustic.periodic.thermal_length"]
        )
        assert 1.0 < row["acoustic.periodic.tortuosity"] < 2.0
        assert row["acoustic.periodic.thermal_permeability"] > row["acoustic.periodic.permeability"]
    for name in ("tortuosity", "permeability", "viscous_length", "thermal_length"):
        stats = report["properties"][f"acoustic.{name}.periodic"]["statistics"]
        assert [s["n"] for s in stats] == [2, 2] and all(s["mean"] > 0 for s in stats)
    with pytest.raises(ConfigError, match="unknown result 'resistivity'"):
        load_config({**data, "rve": {**data["rve"], "properties": ["acoustic.resistivity"]}})
    # the command line
    path = tmp_path / "rods.vti"
    mg.io.save_image(image, path)
    (tmp_path / "materials.yaml").write_text(
        yaml.safe_dump({0: "void", 1: {"young": 1.0, "poisson": 0.3}}), encoding="utf-8"
    )
    args = ["homogenize", str(path), "--materials", str(tmp_path / "materials.yaml"),
            "--property", "acoustic"]  # fmt: skip
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "tortuosity" in text and "viscous_length" in text and "thermal_permeability" in text
    assert cli.main([*args, "--json"]) == 0
    loaded = json.loads(capsys.readouterr().out)
    assert loaded["acoustic.periodic"]["tortuosity3"] == 1.0


def _tau(f, theta, mass, stiffness):
    """The transmission of an infinite panel at the angle ``theta`` from its pressure per
    unit deflection ``stiffness(k, omega)`` (the mass outside): ``1 / |1 + Z cos(theta) /
    (2 rho0 c0)|^2``, ``Z = (S - omega^2 m) / (i omega)``."""
    omega = 2 * np.pi * np.asarray(f, dtype=float)
    k = omega / AIR.sound_speed * np.sin(theta)
    z = (stiffness(k, omega) - omega**2 * mass) / (1j * omega)
    return 1.0 / np.abs(1.0 + z * np.cos(theta) / (2.0 * AIR.impedance)) ** 2


def test_the_sound_transmission_of_a_plate():
    """An infinite plate between two half-spaces of air: at normal incidence the mass law,
    10 log10(1 + (omega m / (2 rho0 c0))^2), whatever its stiffness; in a diffuse field a
    limp plate transmits ln(1 + a^2) / a^2, a = omega m / (2 rho0 c0) (Paris' average, the
    grazing angles resolved), within 1e-4; at the coincidence of its bending waves with the
    trace of the sound, f = c0^2 / (2 pi sin^2 theta) sqrt(m / D), only its damping holds
    the sound back, 1 / (1 + eta omega m cos(theta) / (2 rho0 c0))^2 (Cremer), and its
    critical frequency is c0^2 / (2 pi) sqrt(m / D); its diffuse transmission that of an
    adaptive quadrature within 0.02 dB, the narrow coincidences of a plate little damped
    refined."""
    from scipy.integrate import quad

    f = np.geomspace(50.0, 20000.0, 120)
    omega, z0 = 2 * np.pi * f, AIR.impedance
    m, d, eta = 10.0, 500.0, 0.01
    out = panel_transmission(f, mass=m, bending=d, loss=eta)
    assert out["loss"] == pytest.approx(10 * np.log10(1 + (omega * m / (2 * z0)) ** 2), abs=1e-10)
    limp = panel_transmission(f, mass=m, bending=1e-20, loss=0.0, incidence="diffuse")
    a2 = (omega * m / (2 * z0)) ** 2
    assert limp["transmission"] == pytest.approx(np.log(1 + a2) / a2, rel=1e-4)
    critical = AIR.sound_speed**2 / (2 * np.pi) * np.sqrt(m / d)
    assert out["critical"] == pytest.approx([critical, critical], rel=1e-12)
    theta = np.pi / 4
    fc = critical / np.sin(theta) ** 2
    at = panel_transmission([fc], mass=m, bending=d, loss=eta, incidence=theta)
    cremer = 1 / (1 + eta * 2 * np.pi * fc * m * np.cos(theta) / (2 * z0)) ** 2
    assert at["transmission"][0] == pytest.approx(cremer, rel=1e-10)
    for loss in (0.01, 0.001):
        heard = np.array([0.5, 1.1, 1.5, 3.0, 6.0]) * critical
        diffuse = panel_transmission(heard, mass=m, bending=d, loss=loss, incidence="diffuse",
                                     limit=np.radians(78))  # fmt: skip
        for fi, tl in zip(heard, diffuse["loss"], strict=True):

            def plate(k, w, loss=loss):
                return d * (1 + 1j * loss) * k**4

            def paris(t, fi=fi, plate=plate):
                return _tau(fi, t, m, plate) * np.sin(2 * t)

            breaks = [np.arcsin(np.sqrt(critical / fi))] if fi > critical else None
            mean = quad(paris, 0.0, np.radians(78), points=breaks, limit=400, epsrel=1e-10)[0]
            assert tl == pytest.approx(-10 * np.log10(mean / np.sin(np.radians(78)) ** 2),
                                       abs=0.02)  # fmt: skip


def test_the_sound_transmission_of_a_panel_soft_in_shear():
    """Mindlin's plate, its rotations solved: an isotropic panel under a wave of
    wavenumber k bends and shears in series, F k^2 (D k^2 - omega^2 I) / (D k^2 + F - omega^2
    I) (its rotary inertia I), to round-off; rigid in bending, it is a membrane tensioned
    by F, whose waves of speed sqrt(F / m), slower than sound, coincide with none (Kurtze
    and Watters): the panel then stays above the mass law of a lighter panel at every
    angle, where a plate of the same bending stiffness lets the sound through."""
    f = np.geomspace(50.0, 20000.0, 120)
    m, d, shear, inertia, eta = 10.0, 500.0, 2e5, 1e-4, 0.01
    dc, fc = d * (1 + 1j * eta), shear * (1 + 1j * eta)
    for theta in (0.3, 1.0):
        out = panel_transmission(f, mass=m, bending=d, shear=shear, inertia=inertia,
                                 loss=eta, incidence=theta)  # fmt: skip
        mindlin = lambda k, w: (k**2 * fc * (k**2 * dc - w**2 * inertia)  # noqa: E731
                                / (k**2 * dc + fc - w**2 * inertia))  # fmt: skip
        assert out["transmission"] == pytest.approx(_tau(f, theta, m, mindlin), rel=1e-10)
    slow = 0.25 * m * AIR.sound_speed**2  # (shear waves at half the speed of sound)
    for theta in (0.5, 1.2):
        membrane = panel_transmission(f, mass=m, bending=1e12, shear=slow, loss=eta,
                                      incidence=theta)  # fmt: skip
        tension = lambda k, w: slow * (1 + 1j * eta) * k**2  # noqa: E731
        assert membrane["transmission"] == pytest.approx(_tau(f, theta, m, tension), rel=1e-6)
        lighter = _tau(f, theta, 0.75 * m, lambda k, w: 0.0 * k)  # (m - F / c0^2)
        assert np.all(membrane["transmission"] <= lighter * (1 + 1e-6))
        coincidence = [AIR.sound_speed**2 / (2 * np.pi * np.sin(theta) ** 2) * np.sqrt(m / d)]
        plate = panel_transmission(coincidence, mass=m, bending=d, loss=eta, incidence=theta)
        held = panel_transmission(coincidence, mass=m, bending=1e12, shear=slow, loss=eta,
                                  incidence=theta)  # fmt: skip
        assert plate["transmission"][0] > 100 * held["transmission"][0]


def test_the_sound_transmission_of_anisotropic_panels():
    """An orthotropic panel bends along x by D11 and along the direction phi by D11 c^4 +
    2 (D12 + 2 D66) c^2 s^2 + D22 s^4 (Kirchhoff), to round-off; turned by a quarter of a
    turn, its stiffnesses swapped, it transmits along the direction turned as before, its
    two critical frequencies swapped; an unsymmetric panel condenses its membrane forces
    out of the wave (D11 - B11^2 / A11 along x for isotropic layers); a diffuse field
    averages the directions of the plane too."""
    f = np.geomspace(50.0, 20000.0, 60)
    m, eta, theta = 10.0, 0.01, 0.9
    d = np.array([[800.0, 60.0, 0.0], [60.0, 200.0, 0.0], [0.0, 0.0, 90.0]])
    along_x = panel_transmission(f, mass=m, bending=d, loss=eta, incidence=theta)
    plate = lambda k, w, b=d[0, 0]: b * (1 + 1j * eta) * k**4  # noqa: E731
    assert along_x["transmission"] == pytest.approx(_tau(f, theta, m, plate), rel=1e-10)
    phi = 0.6
    c, s = np.cos(phi), np.sin(phi)
    bend = d[0, 0] * c**4 + 2 * (d[0, 1] + 2 * d[2, 2]) * c**2 * s**2 + d[1, 1] * s**4
    oblique = panel_transmission(f, mass=m, bending=d, loss=eta, incidence=theta, azimuth=phi)
    plate = lambda k, w: bend * (1 + 1j * eta) * k**4  # noqa: E731
    assert oblique["transmission"] == pytest.approx(_tau(f, theta, m, plate), rel=1e-10)
    swapped = d[np.ix_([1, 0, 2], [1, 0, 2])]
    shear = np.array([[3e5, 0.0], [0.0, 1e5]])
    one = panel_transmission(f, mass=m, bending=d, shear=shear, loss=eta, incidence=0.7,
                             azimuth=0.3)  # fmt: skip
    two = panel_transmission(f, mass=m, bending=swapped, shear=shear[::-1, ::-1], loss=eta,
                             incidence=0.7, azimuth=0.3 + np.pi / 2)  # fmt: skip
    assert two["transmission"] == pytest.approx(one["transmission"], rel=1e-10)
    assert two["critical"] == pytest.approx(one["critical"][::-1], rel=1e-12)
    a = 3.0e5 * np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.35]])
    b = 40.0 * np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.35]])
    coupled = panel_transmission(f, mass=m, bending=d, membrane=a, coupling=b, loss=eta,
                                 incidence=theta)  # fmt: skip
    reduced = d[0, 0] - b[0, 0] ** 2 / a[0, 0]
    plate = lambda k, w: reduced * (1 + 1j * eta) * k**4  # noqa: E731
    assert coupled["transmission"] == pytest.approx(_tau(f, theta, m, plate), rel=1e-10)
    diffuse = panel_transmission(f, mass=m, bending=d, shear=shear, loss=eta,
                                 incidence="diffuse", limit=np.radians(78))  # fmt: skip
    assert diffuse["transmission_by_angle"].shape == (f.size, diffuse["angles"].size)
    assert np.all(np.diff(diffuse["loss"][:20]) > 0)  # (the mass law, below coincidence)
    with pytest.raises(ValueError, match="both"):
        panel_transmission(f, mass=m, bending=d, membrane=a)


def test_the_weighted_sound_reduction_index():
    """ISO 717-1: the reference curve moved by steps of 1 dB as high as the sum of its
    excess over the loss in the 16 bands of a third of an octave from 100 Hz to 3150 Hz
    stays within 32 dB, Rw its value at 500 Hz: a flat loss of 30 dB has Rw = 30 (the curve
    26 dB above it in all at 22 dB down, 35 at 21); the reference curve itself raised by
    3 dB has Rw = 57 (2 dB more of excess in each band, 32 in all); the bands average the
    transmission over their sixths of an octave on each side (a flat transmission its own
    loss), and the mass law gains 6 dB per octave in them."""
    rw, curve = weighted_reduction(np.full(16, 30.0))
    assert rw == 30.0 and curve[7] == 30.0
    assert weighted_reduction(REFERENCE_CURVE + 3.0)[0] == 57.0
    assert THIRD_OCTAVES[7] == pytest.approx(501.187, rel=1e-6) and THIRD_OCTAVES.size == 16
    assert band_loss(lambda f: np.full(f.shape, 1e-3)) == pytest.approx(np.full(16, 30.0))
    mass = band_loss(lambda f: panel_transmission(f, mass=50.0, bending=1e-20,
                                                  loss=0.0)["transmission"])  # fmt: skip
    assert (mass[3:] - mass[:-3])[::3] == pytest.approx(np.full(5, 6.02), abs=0.05)
    with pytest.raises(ValueError, match="16"):
        weighted_reduction(np.zeros(15))


def test_the_sound_transmission_of_a_sandwich_with_thick_faces():
    """Thick faces bend about their own middles in parallel with the sandwich that the shear
    of its core softens (Allen): ``S = Df k^4 + F k^2 (D0 k^2 - omega^2 I) / (D0 k^2 + F -
    omega^2 I)``, ``D0 = D - Df``, to round-off, with a loss on the bending and another on
    the shear; a core rigid in shear makes it the plate of the whole ``D``, a core that
    shears freely the faces alone (laminated glass: two panes decoupled by their
    interlayer coincide at the critical frequency of their own bending)."""
    f = np.geomspace(50.0, 20000.0, 120)
    m, d, faces, shear, inertia = 16.0, 1900.0, 480.0, 1e5, 2e-4
    eb, es = 0.005, 0.4
    db, fb, eb_ = d * (1 + 1j * eb), shear * (1 + 1j * es), faces * (1 + 1j * eb)
    for theta in (0.4, 1.1):
        out = panel_transmission(f, mass=m, bending=d, shear=shear, inertia=inertia,
                                 faces=faces, loss=(eb, es), incidence=theta)  # fmt: skip

        def allen(k, w):
            d0 = db - eb_
            return eb_ * k**4 + k**2 * fb * (k**2 * d0 - w**2 * inertia) / (
                k**2 * d0 + fb - w**2 * inertia)  # fmt: skip

        assert out["transmission"] == pytest.approx(_tau(f, theta, m, allen), rel=1e-10)
    theta = 1.0
    rigid = panel_transmission(f, mass=m, bending=d, shear=1e15, faces=faces, loss=eb,
                               incidence=theta)  # fmt: skip
    plate = panel_transmission(f, mass=m, bending=d, loss=eb, incidence=theta)
    assert rigid["transmission"] == pytest.approx(plate["transmission"], rel=1e-5)
    free = panel_transmission(f, mass=m, bending=d, shear=1e-9, faces=faces, loss=eb,
                              incidence=theta)  # fmt: skip
    alone = panel_transmission(f, mass=m, bending=faces, loss=eb, incidence=theta)
    assert free["transmission"] == pytest.approx(alone["transmission"], rel=1e-6)
    with pytest.raises(ValueError, match="loss"):
        panel_transmission(f, mass=m, bending=d, loss=(0.01, 0.02, 0.03))
