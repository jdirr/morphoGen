"""Waves in homogenized viscoelastic media and the damped Bloch waves of periodic cells.

Exact references: the Christoffel problem of isotropic and cubic media, the plane waves
of the effective laminate across its layers (Reuss of the wave moduli, the mean density),
the transfer matrices of Rytov for the Bloch waves across a viscoelastic laminate (the
wave finite elements to 1e-7 with 10-node elements, converging as h^2 with 4-node ones)
and in a band gap of an elastic one (Bragg's attenuation without dissipation), the damped
Bloch waves of a cell with an inclusion tending to the waves of its homogenized medium as
(kL)^2 at long wavelengths; in homogenize, the configurations and RVE studies.
"""

import numpy as np
import pytest

import morphogen as mg
from helpers import box_mesh
from morphogen.homogenization import Material, homogenize
from morphogen.homogenization.attenuation import (
    MODES,
    bloch_attenuation,
    christoffel,
    laminate_bloch,
    mean_density,
    plane_waves,
    wave_attenuation,
)
from morphogen.homogenization.harmonic import entry_names
from morphogen.homogenization.materials import bulk_shear, isotropic_matrix

VISCO = Material(young=3.0, poisson=0.3, density=1.2, viscoelasticity={
    "shear": [[0.5, 1.0], [0.3, 10.0]], "bulk": [[0.2, 2.0]]})  # fmt: skip
ELASTIC = Material(young=30.0, poisson=0.2, density=2.5)
MATS = {0: VISCO, 1: ELASTIC}


def moduli(material, omega):
    """The complex bulk and shear moduli of a material at ``omega``."""
    k, g = bulk_shear(material.young, material.poisson)
    if material.viscoelasticity is None:
        return complex(k), complex(g)
    return material.viscoelasticity.complex_moduli(omega, k, g)


def laminate_cell(nx, order=1, viscous=0.625):
    """A period of layers normal to x: the viscoelastic one below ``viscous``."""
    return box_mesh((nx, 1, 1), upper=(1.0, 1.0, 1.0), order=order,
                    phase=lambda c: (c[:, 0] >= viscous).astype(int))  # fmt: skip


def test_plane_waves_of_isotropic_and_cubic_media():
    omega = np.array([0.1, 1.0, 10.0])
    tensors = []
    for w in omega:
        k, g = moduli(VISCO, w)
        lame = (k - 2 * g / 3) * isotropic_matrix(1.0, 0.0)
        tensors.append(lame + g * isotropic_matrix(0.0, 1.0))
    waves = plane_waves(np.array(tensors), 1.2, omega, directions=[[2.0, 0, 0], [1, 1, 1]])
    assert waves.moduli.shape == (3, 2, 3) and MODES == ("P", "S1", "S2")
    assert np.allclose(waves.directions[1], np.ones(3) / np.sqrt(3))
    for i, w in enumerate(omega):
        k, g = moduli(VISCO, w)
        for j in range(2):
            assert np.allclose(waves.moduli[i, j], [k + 4 * g / 3, g, g], rtol=1e-12)
            n = waves.directions[j]
            assert abs(abs(waves.polarizations[i, j, 0] @ n) - 1.0) < 1e-12  # P along n
            assert np.allclose(waves.polarizations[i, j, 1:] @ n, 0.0, atol=1e-12)
    k = omega[:, None, None] * np.sqrt(1.2 / waves.moduli)
    assert np.allclose(waves.wavenumbers, k, rtol=1e-12)
    assert np.all(waves.attenuation > 0) and np.all(waves.wavenumbers.real > 0)
    assert np.allclose(waves.phase_velocity, omega[:, None, None] / k.real)
    assert np.allclose(waves.quality * waves.inverse_quality, 1.0)
    assert np.allclose(waves.loss_per_wavelength, waves.attenuation * waves.wavelengths)
    # weak losses: the loss per wavelength is about pi / Q
    weak = np.abs(waves.inverse_quality) < 0.05
    assert np.allclose(waves.loss_per_wavelength[weak], np.pi * waves.inverse_quality[weak],
                       rtol=0.01)  # fmt: skip
    iso = waves.isotropic_waves()
    assert np.allclose(iso["wavenumbers"], k[:, 0, :2], rtol=1e-12)
    entries = waves.entries()
    assert tuple(entries) == entry_names("wave_attenuation", 3)
    assert entries["s_attenuation_2"] == pytest.approx(waves.attenuation[1, 0, 1])
    assert entries["p_inverse_quality_3"] == pytest.approx(waves.inverse_quality[2, 0, 0])
    # an elastic cubic crystal: the classic speeds along <100> and <110>
    c11, c12, c44 = 168.4, 121.4, 75.4
    cubic = np.zeros((6, 6))
    cubic[:3, :3] = c12
    cubic[np.arange(3), np.arange(3)] = c11
    cubic[np.arange(3, 6), np.arange(3, 6)] = c44
    assert np.allclose(christoffel(cubic, [0, 0, 5]), np.diag([c44, c44, c11]))
    crystal = plane_waves(cubic, 8.96, [1.0], directions=[[1, 0, 0], [1, 1, 0]])
    assert np.allclose(crystal.moduli[0, 0], [c11, c44, c44])
    assert np.allclose(crystal.moduli[0, 1], [(c11 + c12 + 2 * c44) / 2, c44, (c11 - c12) / 2])
    assert np.all(crystal.attenuation == 0) and np.all(np.isinf(crystal.quality))
    with pytest.raises(ValueError, match="frequencies"):
        plane_waves(cubic, 8.96)
    with pytest.raises(ValueError, match="density"):
        plane_waves(cubic, 0.0, [1.0])
    with pytest.raises(ValueError, match="direction"):
        plane_waves(cubic, 1.0, [1.0], directions=[[0, 0, 0]])


def test_homogenized_laminate_waves_and_homogenize():
    """Across the layers, the wave moduli of the effective laminate are in series (Reuss)
    and its density the mean one: exact on the mesh of the cell."""
    omega = np.array([0.1, 1.0, 10.0])
    cell = laminate_cell(8)
    assert mean_density(cell, MATS) == pytest.approx(0.625 * 1.2 + 0.375 * 2.5, rel=1e-12)
    waves = wave_attenuation(cell, MATS, omega, directions=[[1, 0, 0]])
    for i, w in enumerate(omega):
        (kv, gv), (ke, ge) = moduli(VISCO, w), moduli(ELASTIC, w)
        p = 1.0 / (0.625 / (kv + 4 * gv / 3) + 0.375 / (ke + 4 * ge / 3))
        s = 1.0 / (0.625 / gv + 0.375 / ge)
        assert np.allclose(waves.moduli[i, 0], [p, s, s], rtol=1e-11)
    out = homogenize(cell, MATS, properties=["wave_attenuation"], frequencies=omega)
    res = out["wave_attenuation.periodic"]
    assert res["kind"] == "waves" and res["attenuation"].shape == (3, 3, 3)
    assert np.allclose(res["attenuation"][:, 0], waves.attenuation[:, 0], rtol=1e-12)
    assert set(entry_names("wave_attenuation", 3)) <= set(res)
    with pytest.raises(ValueError, match="density"):
        wave_attenuation(cell, {0: Material(young=3.0, poisson=0.3), 1: ELASTIC}, omega)


def test_bloch_waves_across_a_laminate_are_those_of_rytov():
    """The wave finite elements against the transfer matrices of Rytov: the P and S waves
    across viscoelastic layers, and the waves of an elastic laminate in a band gap."""
    layers = [(0.625, VISCO), (0.375, ELASTIC)]
    omega = np.array([0.05, 0.3, 1.0])
    for wave, kind in (("p", "P"), ("s", "S")):
        exact = laminate_bloch(layers, omega, wave=wave, axis=0).wavenumbers[:, 0]
        assert np.all(exact.real > 0) and np.all(exact.imag < 0)
        fine = bloch_attenuation(laminate_cell(16, order=2), MATS, omega, count=4)
        assert np.allclose(fine.of(kind)["wavenumbers"], exact, rtol=1e-7)
        assert np.allclose(fine.coherence[:, :3], 1.0) and np.all(fine.coherence[:, 3] < 0.5)
        coarse = [bloch_attenuation(laminate_cell(n), MATS, omega, count=4) for n in (16, 32)]
        assert np.all(np.isnan(coarse[0].multipliers[:, 3]))  # a face of one node: 3 waves
        errors = [np.abs(c.of(kind)["wavenumbers"] - exact) for c in coarse]
        assert np.all(errors[0] < 2e-4 * np.abs(exact))
        assert np.allclose(errors[0] / errors[1], 4.0, rtol=0.05)  # h^2
    # an elastic laminate: Bragg's attenuation in its first band gap, none in the homogenized
    soft = Material(young=1.0, poisson=0.3, density=1.0)
    hard = Material(young=20.0, poisson=0.3, density=3.0)
    sweep = np.linspace(0.2, 4.0, 200)
    rytov = laminate_bloch([(0.5, soft), (0.5, hard)], sweep, wave="p", axis=0)
    gap = sweep[rytov.attenuation[:, 0] > 1e-8]
    assert gap.size and np.all(rytov.attenuation[sweep < gap[0], 0] < 1e-12)
    inside = np.array([gap[gap.size // 2]])
    exact = laminate_bloch([(0.5, soft), (0.5, hard)], inside, wave="p", axis=0)
    assert exact.multipliers[0, 0].real < 0 and abs(exact.multipliers[0, 0].imag) < 1e-12
    cell = laminate_cell(16, order=2, viscous=0.5)
    bloch = bloch_attenuation(cell, {0: soft, 1: hard}, inside, count=3)
    found = bloch.of("P")
    assert found["attenuation"][0] == pytest.approx(exact.attenuation[0, 0], rel=1e-5)
    homogenized = wave_attenuation(cell, {0: soft, 1: hard}, inside)
    assert np.all(np.abs(homogenized.attenuation) < 1e-12 * found["attenuation"][0])


def test_damped_bloch_waves_tend_to_the_homogenized_medium():
    """A cell with an inclusion: the damped Bloch waves along x tend to the plane waves of
    the homogenized medium when the wavelength grows (their gap, of the order of (kL)^2,
    of the moduli at each frequency)."""

    def sphere(c):
        return (np.linalg.norm(c - 0.5, axis=1) < 0.3).astype(int)

    cell = box_mesh((6, 6, 6), upper=(1.0, 1.0, 1.0), phase=sphere)
    omega = np.array([0.02, 0.2])
    bloch = bloch_attenuation(cell, MATS, omega, count=6)
    homogenized = wave_attenuation(cell, MATS, omega, directions=[[1, 0, 0]])
    assert np.all(bloch.wave("P") == 0) and np.all(bloch.wave("S") == 1)
    for kind, column in (("P", 0), ("S", 1)):
        k_bloch = bloch.of(kind)["wavenumbers"]
        k_homogenized = homogenized.wavenumbers[:, 0, column]
        gap = np.abs(k_bloch - k_homogenized) / np.abs(k_homogenized)
        assert gap[0] < 2e-5 and gap[1] > 10.0 * gap[0]  # the scattering, as (kL)^2
    assert np.all(bloch.coherence[:, 3:] < 0.5)  # the evanescent waves of the face
    with pytest.raises(ValueError, match="axis"):
        bloch_attenuation(cell, MATS, omega, axis=3)
    with pytest.raises(ValueError, match="density"):
        bloch_attenuation(cell, {0: Material(young=3.0, poisson=0.3), 1: ELASTIC}, omega)
    with pytest.raises(ValueError, match="wave"):
        laminate_bloch([(1.0, ELASTIC)], omega, wave="q")


def test_the_waves_of_an_undamped_cell_come_in_the_order_of_their_phases():
    """No wave of an elastic cell decays: the longest, P, comes first at every frequency, and
    the S wave is the faster of the two (a fibre across the waves makes them different)."""

    def fibre(c):
        return (np.abs(c[:, [0, 2]] - 0.5).max(axis=1) < 0.3).astype(int)

    cell = box_mesh((5, 5, 5), upper=(1.0, 1.0, 1.0), phase=fibre)
    soft = Material(young=3.0, poisson=0.3, density=1.2)
    bloch = bloch_attenuation(cell, {0: soft, 1: ELASTIC}, np.linspace(0.02, 0.2, 7), count=3)
    assert np.all(np.abs(bloch.attenuation) < 1e-7)
    assert np.all(bloch.wavenumbers.real[:, 1:] > 1.02 * bloch.wavenumbers.real[:, :-1])
    assert np.all(bloch.wave("P") == 0) and np.all(bloch.wave("S") == 1)


def test_rve_statistics_of_wave_attenuation(tmp_path):
    """The attenuation of the P and S waves of random layers is a property of RVE studies
    (its entries numbered by the frequencies)."""
    import json

    from morphogen import pipeline
    from morphogen.config import ConfigError, load_config

    data = {
        "model": {"type": "random_laminate", "thickness": 0.9, "spacing": 1.1},
        "domain": {"periodic": True},
        "seed": 3,
        "voxels": {"voxel_size": 1.0},
        "homogenization": {"method": "fft", "frequencies": [0.1, 10.0],
                           "properties": ["wave_attenuation"],
                           "materials": {0: VISCO.to_config(), 1: ELASTIC.to_config()}},
        "rve": {"sizes": [4.0, 6.0], "realizations": [2, 2], "bootstrap": 0,
                "properties": ["wave_attenuation.s_attenuation_2",
                               "wave_attenuation.p_velocity_1.periodic"]},
        "outputs": {"directory": str(tmp_path / "out"), "name": "stack"},
    }  # fmt: skip
    outdir = pipeline.run(load_config(data))
    report = json.loads((outdir / "rve_report.json").read_text(encoding="utf-8"))
    stats = report["properties"]["wave_attenuation.s_attenuation_2.periodic"]["statistics"]
    assert [s["n"] for s in stats] == [2, 2] and stats[0]["mean"] > 0
    with pytest.raises(ConfigError, match="unknown result"):
        load_config({**data, "rve": {**data["rve"], "properties": ["wave_attenuation.q_1"]}})
    materials = {0: {"young": 3.0, "poisson": 0.3}, 1: ELASTIC.to_config()}
    with pytest.raises(ConfigError, match="density"):
        load_config({**data, "homogenization": {**data["homogenization"], "materials": materials}})
    image = mg.VoxelImage(np.repeat(np.arange(8)[None, None, :] >= 5, 2, axis=0).repeat(2, axis=1)
                          .astype(np.uint8), 1.0, periodic=True)  # fmt: skip
    voxels = wave_attenuation(image, MATS, [1.0], directions=[[0, 0, 1]], tol=1e-11)
    mesh = wave_attenuation(box_mesh((2, 2, 8), upper=(1.0, 1.0, 1.0),
                                     phase=lambda c: (c[:, 2] >= 0.625).astype(int)),
                            MATS, [1.0], directions=[[0, 0, 1]])  # fmt: skip
    assert np.allclose(voxels.moduli, mesh.moduli, rtol=1e-8)
