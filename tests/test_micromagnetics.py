"""Micromagnetics of microstructures: magnetic domains and their evolution in a field
(morphogen.homogenization.micromagnetics, theory.md §138).

Exact references: the coherent rotation of Stoner and Wohlfarth (the switching field of
a uniform uniaxial cell at an angle to its easy axis); Bloch's wall (its profile
``tanh(x / δ)`` and its energy ``4 sqrt(A K1)``); layers magnetized across them (their
demagnetizing field ``−(M − ⟨M⟩)``); the precession and the damping of a uniform
magnetization in a field (Larmor's frequency, ``tan(θ/2)`` decaying exponentially); the
derivatives of the energy against the effective field.
"""

import math

import numpy as np
import pytest

from morphogen.homogenization.magnetics import MU0
from morphogen.homogenization.micromagnetics import (
    GAMMA0,
    Ferromagnet,
    Micromagnet,
    hysteresis,
    loop_fields,
    run_hysteresis,
)
from morphogen.image import VoxelImage

COBALT = Ferromagnet(saturation=1.4e6, exchange=3.0e-11, anisotropy=4.5e5)


def image(shape, phases=None, spacing=2e-9):
    data = np.ones(shape, dtype=np.uint8) if phases is None else phases.astype(np.uint8)
    return VoxelImage(data, spacing, periodic=True)


def test_the_effective_field_is_the_derivative_of_the_energy():
    """``H_eff = −(1 / μ0 Ms) δE/δm``: the change of the energy along a small change of
    the magnetization of the voxels, by finite differences, with every term (exchange
    between two phases, uniaxial and cubic anisotropies, grains, demagnetizing field)."""
    rng = np.random.default_rng(0)
    phases = rng.integers(0, 3, (6, 5, 4))
    magnets = {1: COBALT, 2: Ferromagnet(4.8e5, 1.0e-11, -1.0e4, law="cubic")}
    grains = rng.integers(0, 3, phases.shape)
    euler = rng.uniform(0.0, 180.0, (3, 3))
    cell = Micromagnet(image(phases.shape, phases), magnets, grains=grains,
                       orientations=euler, coupling=0.5, demagnetizing=[0.1, 0.2, 0.7])  # fmt: skip
    m = cell.initial("random", seed=1)
    applied = np.array([1e5, -2e5, 3e5])
    h = cell.field(m, applied)
    dm = cell._normalized(m + 1e-4 * rng.normal(size=m.shape)) - m
    e0 = cell.energies(m - 0.5 * dm, applied)["total"]
    e1 = cell.energies(m + 0.5 * dm, applied)["total"]
    work = -MU0 * np.sum(cell.ms[..., None] * cell.voxel * h * dm)
    assert e1 - e0 == pytest.approx(work, rel=1e-5)


def test_the_coherent_rotation_of_stoner_and_wohlfarth():
    """A uniform uniaxial cell in a field at ψ to its easy axis switches at ``H_K
    (cos^(2/3) ψ + sin^(2/3) ψ)^(−3/2)``: its coercive field within a step of the loop,
    its remanence ``cos ψ`` (the easy axis, projected on the field)."""
    hk = COBALT.anisotropy_field
    for degrees in (10.0, 30.0):
        psi = math.radians(degrees)
        switching = hk * (math.cos(psi) ** (2 / 3) + math.sin(psi) ** (2 / 3)) ** -1.5
        direction = (math.sin(psi), 0.0, math.cos(psi))
        loop = hysteresis(image((2, 2, 2)), {1: COBALT}, loop_fields(1.2 * hk, 60, direction),
                          tol=1e-7)  # fmt: skip
        step = 2.4 * hk / 60
        assert loop.coercivity == pytest.approx(switching, abs=step)
        assert loop.remanence == pytest.approx(math.cos(psi), abs=1e-4)
        assert set(loop.entries()) >= {"coercivity", "remanence", "field_1"}


def test_a_bloch_wall():
    """Two domains up and down along z in a row of voxels along x: two Bloch walls, the
    magnetization turning in the plane of the walls (no magnetic charge), each of the
    energy ``4 sqrt(A K1)`` per unit area and of the profile ``tanh(x / δ)``."""
    delta = COBALT.wall_width
    h = delta / 4.0
    n = 128
    x = (np.arange(n) + 0.5) * h
    theta = np.where(x < n * h / 2, 0.0, np.pi) + 0.3 * np.sin(2 * np.pi * x / (n * h))
    m = np.zeros((n, 1, 1, 3))
    m[:, 0, 0, 1], m[:, 0, 0, 2] = np.sin(theta), np.cos(theta)
    cell = Micromagnet(image((n, 1, 1), spacing=h), {1: COBALT})
    relaxed, _ = cell.relax(m, (0.0, 0.0, 0.0), tol=1e-9, maxiter=50000)
    energy = cell.energies(relaxed, (0.0, 0.0, 0.0))
    area = h * h
    assert energy["total"] == pytest.approx(2 * COBALT.wall_energy * area, rel=0.01)
    assert abs(energy["demagnetizing"]) < 1e-9 * abs(energy["total"])
    mz = relaxed[:, 0, 0, 2]
    i = n // 4 + int(np.argmin(np.abs(mz[n // 4 : 3 * n // 4])))  # the wall in the middle
    j = i + 1 if mz[i] * mz[i + 1] <= 0 else i - 1
    centre = x[i] + (x[j] - x[i]) * mz[i] / (mz[i] - mz[j])
    model = -np.tanh((x - centre) / delta)
    near = np.abs(x - centre) < 4 * delta
    assert np.max(np.abs(mz[near] - model[near])) < 0.03


def test_the_field_of_layers_magnetized_across_them():
    """Layers of a magnet and of a nonmagnetic phase along z, magnetized along z: the
    demagnetizing field is ``−Ms (1 − f)`` in the magnet and ``Ms f`` beside it, to the
    rounding (an infinite medium); with the tensor of a thin film normal to z, ``−Ms`` in
    the magnet and 0 beside it."""
    phases = np.zeros((1, 1, 16), dtype=np.uint8)
    phases[..., :6] = 1
    f = 6 / 16
    m = np.zeros((1, 1, 16, 3))
    m[..., :6, 2] = 1.0
    for demag, inside, outside in ((None, -(1 - f), f), ([0.0, 0.0, 1.0], -1.0, 0.0)):
        cell = Micromagnet(image(phases.shape, phases), {1: COBALT}, demagnetizing=demag)
        field = cell.demag_field(m)[..., 2] / COBALT.saturation
        np.testing.assert_allclose(field[..., :6], inside, atol=1e-12)
        np.testing.assert_allclose(field[..., 6:], outside, atol=1e-12)


def test_the_precession_and_the_damping_of_a_uniform_magnet():
    """A uniform magnet without anisotropy in a field along z, tilted by 30°: it precesses
    at ``γ0 H / (1 + α²)`` and ``tan(θ/2)`` decays as ``exp(−α γ0 H t / (1 + α²))``."""
    soft = Ferromagnet(saturation=8.0e5, exchange=1.3e-11)
    cell = Micromagnet(image((2, 2, 2)), {1: soft})
    theta0, field, alpha = math.radians(30.0), 1.0e5, 0.1
    m0 = (math.sin(theta0), 0.0, math.cos(theta0))
    rate = GAMMA0 * field / (1 + alpha**2)
    duration = 3 * 2 * math.pi / rate
    run = cell.llg(cell.initial(m0), (0.0, 0.0, field), duration, damping=alpha, tol=1e-7,
                   frames=4)  # fmt: skip
    m = run.means[-1] / soft.saturation
    theta = 2 * math.atan(math.tan(theta0 / 2) * math.exp(-alpha * rate * duration))
    phi = rate * duration  # (the precession turns about +z clockwise: φ decreases)
    expected = (math.sin(theta) * math.cos(-phi), math.sin(theta) * math.sin(-phi),
                math.cos(theta))  # fmt: skip
    np.testing.assert_allclose(m, expected, atol=2e-5)
    assert len(run.states) == 4 and run.frame_times[-1] == pytest.approx(duration)


def test_errors_of_the_magnets():
    with pytest.raises(ValueError, match="saturation"):
        Ferromagnet(saturation=0.0, exchange=1e-11)
    with pytest.raises(ValueError, match="law"):
        Ferromagnet(saturation=1e6, exchange=1e-11, law="hexagonal")
    with pytest.raises(ValueError, match="no voxel"):
        Micromagnet(image((2, 2, 2), np.zeros((2, 2, 2))), {1: COBALT})
    with pytest.raises(ValueError, match="coupling"):
        Micromagnet(image((2, 2, 2)), {1: COBALT}, coupling=2.0)
    assert COBALT.exchange_length == pytest.approx(math.sqrt(2 * 3e-11 / (MU0 * 1.4e6**2)))


def test_the_hysteresis_of_the_runs(tmp_path):
    """The ferromagnet of a material (from its configuration and back); the property
    'hysteresis' of homogenize (a uniform uniaxial cell at 30° to the field switches at
    the field of Stoner and Wohlfarth, its image in units of ``length_unit``), of the
    configurations and of the runs (the loop and the domains written, the coercive field
    and the remanence among the results and the entries of RVE studies); errors."""
    import csv

    from morphogen import io
    from morphogen.config import ConfigError, load_config
    from morphogen.homogenization.apparent import homogenize
    from morphogen.homogenization.materials import Material, any_oriented
    from morphogen.pipeline import run

    spec = {"saturation": 1.4e6, "exchange": 3.0e-11, "anisotropy": 4.5e5}
    cobalt = Material.from_config({"young": 2.1e11, "poisson": 0.31, "ferromagnet": spec})
    assert cobalt.ferromagnet == COBALT and cobalt.young == 2.1e11
    assert Material.from_config(cobalt.to_config()) == cobalt
    assert any_oriented({1: cobalt})
    assert not any_oriented({1: Material(ferromagnet={"saturation": 1e6, "exchange": 1e-11})})
    with pytest.raises(ValueError, match="exchange"):
        Material(ferromagnet={"saturation": 1.0e6})
    with pytest.raises(ValueError, match="unknown keys"):
        Material(ferromagnet={**spec, "damping": 0.1})
    psi = math.radians(30.0)
    hk = COBALT.anisotropy_field
    options = {"amplitude": 1.2 * hk, "steps": 60, "direction": [math.sin(psi), 0.0,
               math.cos(psi)], "length_unit": 1e-9, "tolerance": 1e-7}  # fmt: skip
    found = homogenize(image((2, 2, 2), spacing=2.0), {1: cobalt}, properties=["hysteresis"],
                       micromagnetics=options)["hysteresis.periodic"]  # fmt: skip
    switching = hk * (math.cos(psi) ** (2 / 3) + math.sin(psi) ** (2 / 3)) ** -1.5
    assert found["coercivity"] == pytest.approx(switching, abs=2.4 * hk / 60)
    assert found["remanence"] == pytest.approx(math.cos(psi), abs=1e-4)
    assert len(found["rows"]) == 121 and found["rows"][0]["step"] == 1
    data = {"model": {"type": "voronoi", "n_cells": 4, "crystal_orientations": True},
            "domain": {"size": 16.0, "periodic": True}, "seed": 2, "voxels": {"shape": 8},
            "homogenization": {"properties": ["hysteresis"], "fields": True,
                               "materials": {1: {"ferromagnet": spec}},
                               "micromagnetics": {"amplitude": 1.0e6, "steps": 4,
                                                  "length_unit": 1e-9, "keep": [1, 3]}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "cobalt"}}  # fmt: skip
    config = load_config(data, base_dir=tmp_path)
    assert config.homogenization.method == "fft"  # (auto: the domains are those of voxels)
    out = run(config)
    with open(out / "results.csv", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    assert 0.0 < row["hysteresis.periodic.remanence"] < 1.0
    assert 0.0 < row["hysteresis.periodic.coercivity"] < 1.0e6
    assert row["hysteresis.periodic.field_3"] == 0.0
    with open(out / "cobalt_0000_hysteresis_periodic.csv", newline="") as stream:
        loop = list(csv.DictReader(stream))
    assert len(loop) == 9 and float(loop[2]["magnetization"]) == pytest.approx(
        row["hysteresis.periodic.remanence"])  # fmt: skip
    written = sorted(p.name for p in out.glob("cobalt_0000_hysteresis_periodic_*.vti"))
    assert written == ["cobalt_0000_hysteresis_periodic_1.vti",
                       "cobalt_0000_hysteresis_periodic_3.vti"]  # fmt: skip
    arrays = {im.name: im.data for im in io.read_vti(out / written[0])}
    norms = np.sqrt(sum(arrays[f"m_{a}"].astype(float) ** 2 for a in "xyz"))
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    study = {**data, "model": {"type": "voronoi", "intensity": 1e-3,
                               "crystal_orientations": True},
             "domain": {"periodic": True}, "voxels": {"voxel_size": 2.0},
             "rve": {"sizes": [16.0], "realizations": [1],
                     "properties": ["hysteresis.coercivity", "hysteresis.remanence"]}}  # fmt: skip
    assert load_config(study, base_dir=tmp_path).rve.properties == [
        "hysteresis.coercivity", "hysteresis.remanence"]  # fmt: skip
    study["rve"]["properties"] = ["hysteresis.switching"]
    with pytest.raises(ConfigError, match="unknown result 'switching'"):
        load_config(study, base_dir=tmp_path)
    homog = data["homogenization"]
    for change, match in (({"micromagnetics": {"amplitude": 1e6, "steps": 0}}, "steps"),
                          ({"micromagnetics": {"steps": 4}}, "amplitude"),
                          ({"micromagnetics": None}, "options of the loop"),
                                        ({"materials": {1: {"young": 1e9, "poisson": 0.3}}},
                           "ferromagnetic phase"),
                          ({"properties": ["bulk_modulus"]}, "property 'hysteresis'")):  # fmt: skip
        with pytest.raises(ConfigError, match=match):
            load_config({**data, "homogenization": {**homog, **change}}, base_dir=tmp_path)
    with pytest.raises(ConfigError, match="voxel images"):
        load_config({**data, "mesh": {"size": 4.0}, "homogenization": {**homog, "method": "fe"}},
                    base_dir=tmp_path)  # fmt: skip
    with pytest.raises(ValueError, match="voxel images"):
        run_hysteresis(image((2, 2, 2)).data, {1: cobalt}, options)
    with pytest.raises(ValueError, match="no ferromagnetic phase"):
        run_hysteresis(image((2, 2, 2)), {1: Material(young=1e9, poisson=0.3)}, options)


@pytest.mark.slow
def test_thermal_fluctuations_reach_boltzmann():
    """Independent macrospins (no exchange, no magnetostatic field between the voxels) at
    300 K, by the stochastic equation of Brown: in a field, their mean magnetization along
    it is Langevin's ``coth ξ − 1/ξ`` (``ξ = μ0 Ms V H / k_B T = 2``); with a uniaxial
    anisotropy ``σ = K V / k_B T = 3`` and no field, ``⟨m_z²⟩`` is Boltzmann's
    ``∫ x² e^(σx²) / ∫ e^(σx²)`` (the default steps, within a percent)."""
    from morphogen.homogenization.micromagnetics import BOLTZMANN

    temperature, h = 300.0, 2e-9
    volume = h**3
    cubes = image((16, 16, 16), spacing=h)
    soft = Ferromagnet(saturation=8e5, exchange=0.0)
    xi = 2.0
    field = xi * BOLTZMANN * temperature / (MU0 * soft.saturation * volume)
    period = 2 * math.pi / (GAMMA0 * field)
    spins = Micromagnet(cubes, {1: soft}, dipolar=False)
    run = spins.llg(spins.initial((0.0, 0.0, 1.0)), (0.0, 0.0, field), 12 * period,
                    damping=1.0, temperature=temperature, seed=1)  # fmt: skip
    mz = run.means[run.times > 2 * period, 2] / soft.saturation
    assert mz.mean() == pytest.approx(1 / math.tanh(xi) - 1 / xi, rel=0.01)
    sigma = 3.0
    hard = Ferromagnet(saturation=8e5, exchange=0.0,
                       anisotropy=sigma * BOLTZMANN * temperature / volume)  # fmt: skip
    spins = Micromagnet(cubes, {1: hard}, dipolar=False)
    run = spins.llg(spins.initial((0.0, 0.0, 1.0)), (0.0, 0.0, 0.0),
                    12 * 2 * math.pi / (GAMMA0 * hard.anisotropy_field), damping=1.0,
                    temperature=temperature, seed=2, frames=7)  # fmt: skip
    found = np.mean([np.mean(state[..., 2] ** 2) for state in run.states[2:]])
    x = np.linspace(-1.0, 1.0, 20001)
    weight = np.exp(sigma * x**2)
    assert found == pytest.approx(np.trapezoid(x**2 * weight, x) / np.trapezoid(weight, x),
                                  rel=0.01)  # fmt: skip


def test_the_thermal_equation_and_its_errors():
    """Without the dipolar field, the demagnetizing field is the mean field of the specimen
    alone; the stochastic dynamics is that of its seed; its errors."""
    cell = Micromagnet(image((4, 4, 4)), {1: COBALT}, dipolar=False,
                       demagnetizing=[0.0, 0.0, 1.0])  # fmt: skip
    m = cell.initial("random", seed=4)
    mean = cell.mean(m)
    np.testing.assert_allclose(cell.demag_field(m), np.broadcast_to([0.0, 0.0, -mean[2]],
                                                                    m.shape))  # fmt: skip
    first = cell.llg(m, (0.0, 0.0, 1e5), 2e-12, damping=0.5, temperature=300.0, seed=7)
    again = cell.llg(m, (0.0, 0.0, 1e5), 2e-12, damping=0.5, temperature=300.0, seed=7)
    np.testing.assert_array_equal(first.final, again.final)
    np.testing.assert_allclose(np.linalg.norm(first.final, axis=-1), 1.0, atol=1e-12)
    assert first.times[-1] == pytest.approx(2e-12) and len(first.times) > 10
    with pytest.raises(ValueError, match="temperature"):
        cell.llg(m, (0.0, 0.0, 0.0), 1e-12, temperature=-1.0)
    with pytest.raises(ValueError, match="damping"):
        cell.llg(m, (0.0, 0.0, 0.0), 1e-12, damping=0.0, temperature=300.0)
    with pytest.raises(RuntimeError, match="more than"):
        cell.llg(m, (0.0, 0.0, 0.0), 1e-9, temperature=300.0, step=1e-15, max_steps=100)
