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
    with open(out / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    assert 0.0 < row["hysteresis.periodic.remanence"] < 1.0
    assert 0.0 < row["hysteresis.periodic.coercivity"] < 1.0e6
    assert row["hysteresis.periodic.field_3"] == 0.0
    with open(out / "cobalt_0000_hysteresis_periodic.csv", encoding="utf-8", newline="") as stream:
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
                          ({"properties": ["bulk_modulus"]}, "'hysteresis' and")):  # fmt: skip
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


def test_the_free_strains_of_magnetostriction():
    """The free strains of a magnetized crystal (Becker & Döring): ``λ100`` along [100] and
    ``λ111`` along [111] when magnetized along them; a polycrystal saturated along z, its
    sixty grains turned by the rotations of the icosahedron (whose orbits average every
    polynomial of degree four as the sphere does), strains by ``(2 λ100 + 3 λ111) / 5``
    along z and half as much the other way across; domains along ±x, ±y and
    ±z in equal shares leave none; isotropic magnetostriction ``(3/2) λs (m ⊗ m − I/3)``;
    the phases read and written."""
    from scipy.spatial.transform import Rotation

    from morphogen.orientations import matrix_to_euler

    lam100, lam111 = 21e-6, -21e-6  # (iron)
    iron = Ferromagnet(1.7e6, 2.1e-11, 4.8e4, law="cubic", magnetostriction=(lam100, lam111))
    one = Micromagnet(image((1, 1, 1)), {1: iron}, dipolar=False)
    assert one.strain(one.initial((0.0, 0.0, 1.0)))[2, 2] == pytest.approx(lam100, rel=1e-12)
    diagonal = np.ones(3) / math.sqrt(3.0)
    along = diagonal @ one.strain(one.initial(diagonal)) @ diagonal
    assert along == pytest.approx(lam111, rel=1e-12)
    turned = Rotation.from_euler("zxz", [0.3, 0.7, 1.1]).as_matrix()
    group = np.array([g @ turned for g in Rotation.create_group("I").as_matrix()])
    cell = Micromagnet(image((5, 4, 3)), {1: iron}, grains=np.arange(60).reshape(5, 4, 3),
                       orientations=matrix_to_euler(group), dipolar=False)  # fmt: skip
    saturated = cell.strain(cell.initial((0.0, 0.0, 1.0)))
    polycrystal = iron.polycrystal_magnetostriction
    assert polycrystal == pytest.approx((2 * lam100 + 3 * lam111) / 5, rel=1e-12)
    np.testing.assert_allclose(saturated, np.diag([-0.5, -0.5, 1.0]) * polycrystal,
                               atol=1e-12 * abs(lam100))  # fmt: skip
    six = Micromagnet(image((6, 1, 1)), {1: iron}, dipolar=False)
    domains = np.repeat(np.vstack([np.eye(3), -np.eye(3)]), 1, axis=0).reshape(6, 1, 1, 3)
    np.testing.assert_allclose(six.strain(domains), 0.0, atol=1e-12 * abs(lam100))
    nickel = Ferromagnet(4.8e5, 9e-12, magnetostriction=-33e-6)
    assert nickel.magnetostriction == (-33e-6, -33e-6) and nickel.magnetostrictive
    tilted = np.array([math.sin(0.4), 0.0, math.cos(0.4)])
    cell = Micromagnet(image((2, 2, 2)), {1: nickel}, dipolar=False)
    expected = 1.5 * -33e-6 * (np.outer(tilted, tilted) - np.eye(3) / 3.0)
    np.testing.assert_allclose(cell.strain(cell.initial(tilted)), expected, atol=1e-18)
    assert Ferromagnet.from_config(iron.to_config()) == iron
    assert nickel.to_config()["magnetostriction"] == -33e-6
    assert "magnetostriction" not in COBALT.to_config() and not COBALT.magnetostrictive
    with pytest.raises(ValueError, match="magnetostriction"):
        Ferromagnet(1e6, 1e-11, magnetostriction=(1e-6, 2e-6, 3e-6))
    with pytest.raises(ValueError, match="magnetostriction"):
        Ferromagnet.from_config({"saturation": 1e6, "exchange": 1e-11,
                                 "magnetostriction": "large"})  # fmt: skip


def test_a_stress_is_an_anisotropy_of_magnetostriction():
    """Under a uniaxial stress ``σ`` along z an isotropic magnetostrictive phase has the
    field and the changes of energy of the uniaxial anisotropy ``(3/2) λs σ`` along z (the
    Villari effect: an easy axis for ``λs σ > 0``, nickel under compression): a loop at ψ
    to z switches at the field of Stoner and Wohlfarth of that anisotropy, and at
    remanence, along z, strains by ``(3/2) λs (cos² ψ − 1/3)`` along the field. For cubic
    crystals turned at random, the field of a stress is the derivative of its energy."""
    lam, sigma = -33e-6, -100e6  # (nickel under a compression of 100 MPa)
    nickel = Ferromagnet(4.8e5, 9e-12, magnetostriction=lam)
    pressed = Micromagnet(image((2, 2, 2)), {1: nickel}, dipolar=False,
                          stress=np.diag([0.0, 0.0, sigma]))  # fmt: skip
    anisotropy = 1.5 * lam * sigma
    equivalent = Micromagnet(image((2, 2, 2)), {1: Ferromagnet(4.8e5, 9e-12, anisotropy)},
                             dipolar=False)  # fmt: skip
    first, second = pressed.initial("random", seed=2), pressed.initial("random", seed=3)
    np.testing.assert_allclose(pressed.magnetoelastic_field(first),
                               equivalent.anisotropy_field(first), atol=1e-9)  # fmt: skip
    change = [cell.energies(first, (0, 0, 0))["total"] - cell.energies(second, (0, 0, 0))["total"]
              for cell in (pressed, equivalent)]  # fmt: skip
    assert change[0] == pytest.approx(change[1], rel=1e-10)
    psi = math.radians(30.0)
    hk = 2.0 * anisotropy / (MU0 * nickel.saturation)
    switching = hk * (math.cos(psi) ** (2 / 3) + math.sin(psi) ** (2 / 3)) ** -1.5
    loop = hysteresis(image((2, 2, 2)), {1: nickel}, loop_fields(1.2 * hk, 60, (
        math.sin(psi), 0.0, math.cos(psi))), dipolar=False, stress=[0, 0, sigma, 0, 0, 0],
                      tol=1e-7)  # fmt: skip
    assert loop.coercivity == pytest.approx(switching, abs=2.4 * hk / 60)
    remanent = 1.5 * lam * (math.cos(psi) ** 2 - 1.0 / 3.0)
    assert loop.magnetostriction_remanence == pytest.approx(remanent, rel=1e-4)
    entries = loop.entries()
    assert entries["magnetostriction"] == loop.magnetostriction[0]
    assert entries["magnetostriction_31"] == loop.magnetostriction[30]
    row = loop.rows()[0]
    assert row["magnetostriction"] == loop.magnetostriction[0] and "e31" in row
    # cubic crystals turned at random: the field is the derivative of the energy
    rng = np.random.default_rng(4)
    iron = Ferromagnet(1.7e6, 0.0, law="cubic", magnetostriction=(21e-6, -21e-6))
    cell = Micromagnet(image((3, 3, 2)), {1: iron}, grains=np.arange(18).reshape(3, 3, 2),
                       orientations=rng.uniform(0.0, 180.0, (18, 3)), dipolar=False,
                       stress=[50e6, -20e6, 80e6, 10e6, -30e6, 25e6])  # fmt: skip
    m = cell.initial("random", seed=5)
    h = cell.field(m, (0.0, 0.0, 0.0))
    dm = cell._normalized(m + 1e-4 * rng.normal(size=m.shape)) - m
    e0 = cell.energies(m - 0.5 * dm, (0.0, 0.0, 0.0))["magnetoelastic"]
    e1 = cell.energies(m + 0.5 * dm, (0.0, 0.0, 0.0))["magnetoelastic"]
    work = -MU0 * np.sum(cell.ms[..., None] * cell.voxel * h * dm)
    assert e1 - e0 == pytest.approx(work, rel=1e-6)
    with pytest.raises(ValueError, match="stress"):
        cell.set_stress([1.0, 2.0])
    with pytest.raises(ValueError, match="symmetric"):
        cell.set_stress([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def test_the_magnetostriction_in_the_runs(tmp_path):
    """A run of the hysteresis of a magnetostrictive polycrystal under a stress: the
    magnetostriction along the field at saturation, at remanence and at each step among
    the results (and the entries of RVE studies), the strain of each step in the loop
    written; the errors of the stress."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.pipeline import run

    iron = {"saturation": 1.7e6, "exchange": 2.1e-11, "anisotropy": 4.8e4, "law": "cubic",
            "magnetostriction": [21e-6, -21e-6]}  # fmt: skip
    data = {"model": {"type": "voronoi", "n_cells": 4, "crystal_orientations": True},
            "domain": {"size": 16.0, "periodic": True}, "seed": 3, "voxels": {"shape": 8},
            "homogenization": {"properties": ["hysteresis"],
                               "materials": {1: {"ferromagnet": iron}},
                               "micromagnetics": {"amplitude": 2.0e5, "steps": 2,
                                                  "length_unit": 1e-9,
                                                  "stress": [0, 0, 50e6, 0, 0, 0],
                                                  "elastic": [211e9, 0.29]}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "iron"}}  # fmt: skip
    out = run(load_config(data, base_dir=tmp_path))
    with open(out / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    saturation = row["hysteresis.periodic.magnetostriction"]
    assert abs(saturation) < 21e-6 and saturation == row["hysteresis.periodic.magnetostriction_1"]
    assert "hysteresis.periodic.magnetostriction_remanence" in row
    with open(out / "iron_0000_hysteresis_periodic.csv", encoding="utf-8", newline="") as stream:
        loop = list(csv.DictReader(stream))
    assert len(loop) == 5 and float(loop[0]["magnetostriction"]) == pytest.approx(saturation)
    strain = [float(loop[0][f"e{k}"]) for k in ("11", "22", "33")]
    assert sum(strain) == pytest.approx(0.0, abs=1e-12)  # (magnetostriction keeps the volume)
    study = {**data, "model": {"type": "voronoi", "intensity": 1e-3,
                               "crystal_orientations": True},
             "domain": {"periodic": True}, "voxels": {"voxel_size": 2.0},
             "rve": {"sizes": [16.0], "realizations": [1],
                     "properties": ["hysteresis.magnetostriction"]}}  # fmt: skip
    assert load_config(study, base_dir=tmp_path).rve.properties == ["hysteresis.magnetostriction"]
    homog = data["homogenization"]
    for key, value in (
        ("stress", [1.0, 2.0]),
        ("stress", [[0, 1, 0], [0, 0, 0], [0, 0, 0]]),
        ("stress", "high"),
        ("elastic", [211e9]),
        ("elastic", [211e9, 0.6]),
    ):
        options = {**homog["micromagnetics"], key: value}
        with pytest.raises(ConfigError, match=key):
            load_config({**data, "homogenization": {**homog, "micromagnetics": options}},
                        base_dir=tmp_path)  # fmt: skip


def test_the_domains_interact_by_their_free_strains():
    """With a homogeneous elasticity (Khachaturyan's microelasticity) the free strains of
    the domains interact. Layers of domains along z and along x, normal to x: the stresses
    of constrained layers, none across them and ``−E / (1 − ν²) [(1 − ν) Δε + ν tr(Δε) I]``
    in their plane, ``Δε`` the free strain less its mean (to the rounding); the same 90°
    domains separated by walls on (101) are compatible, free of stress; a uniform state
    too; the mean stress is the applied one; the field is the derivative of the energy on
    grids of even and odd sizes (their Nyquist modes), for cubic grains turned at random."""
    young, poisson, lam = 30e9, 0.3, 1e-3  # (a giant magnetostriction)
    terfenol = Ferromagnet(8e5, 1e-11, magnetostriction=lam)
    n = 8
    cell = Micromagnet(image((n, 2, 2)), {1: terfenol}, dipolar=False,
                       elasticity=(young, poisson))  # fmt: skip
    m = np.zeros((n, 2, 2, 3))
    m[: n // 2, ..., 2], m[n // 2 :, ..., 0] = 1.0, 1.0
    sigma, free = cell.stress_field(m), cell.free_strain(m)
    change = (free - free.reshape(-1, 3, 3).mean(axis=0))[..., 1:, 1:]
    trace = np.einsum("...ii->...", change)[..., None, None]
    plane = -young / (1 - poisson**2) * ((1 - poisson) * change + poisson * trace * np.eye(2))
    scale = young * lam
    np.testing.assert_allclose(sigma[..., 1:, 1:], plane, atol=1e-12 * scale)
    np.testing.assert_allclose(sigma[..., 0, :], 0.0, atol=1e-12 * scale)
    walls = Micromagnet(image((n, 1, n)), {1: terfenol}, dipolar=False,
                        elasticity=(young, poisson))  # fmt: skip
    i, _, k = np.meshgrid(np.arange(n), [0], np.arange(n), indexing="ij")
    diagonal = np.where(((i + k) % n < n // 2)[..., None], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(walls.stress_field(diagonal), 0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(cell.stress_field(cell.initial((0.3, 0.5, 0.8))), 0.0,
                               atol=1e-12 * scale)  # fmt: skip
    cell.set_stress([1e6, -2e6, 3e6, 5e5, 0.0, 0.0])
    mean = cell.stress_field(m).reshape(-1, 3, 3).mean(axis=0)
    np.testing.assert_allclose(mean, [[1e6, 0, 0], [0, -2e6, 5e5], [0, 5e5, 3e6]], atol=1e-3)
    rng = np.random.default_rng(6)
    iron = Ferromagnet(1.7e6, 0.0, law="cubic", magnetostriction=(2e-4, -1e-4))
    for shape in ((4, 3, 5), (3, 5, 7)):
        count = int(np.prod(shape))
        grains = Micromagnet(image(shape), {1: iron}, grains=np.arange(count).reshape(shape),
                             orientations=rng.uniform(0.0, 180.0, (count, 3)), dipolar=False,
                             elasticity=(200e9, 0.3),
                             stress=[50e6, -20e6, 80e6, 10e6, -30e6, 25e6])  # fmt: skip
        m = grains.initial("random", seed=5)
        h = grains.field(m, (0.0, 0.0, 0.0))
        dm = grains._normalized(m + 1e-4 * rng.normal(size=m.shape)) - m
        e0 = grains.energies(m - 0.5 * dm, (0.0, 0.0, 0.0))["magnetoelastic"]
        e1 = grains.energies(m + 0.5 * dm, (0.0, 0.0, 0.0))["magnetoelastic"]
        work = -MU0 * np.sum(grains.ms[..., None] * grains.voxel * h * dm)
        assert e1 - e0 == pytest.approx(work, rel=1e-6)
    with pytest.raises(ValueError, match="elasticity"):
        grains.set_elasticity((200e9, 0.7))


def _stoner_wohlfarth(fields, psi, start):
    """The angles to the easy axis of a particle of Stoner and Wohlfarth along reduced
    fields ``H / H_K`` at ψ to its axis, each the minimum of ``½ sin² θ − h cos(θ − ψ)``
    nearest to the one before (from ``start``)."""
    from scipy.optimize import minimize

    def energy(x, h):
        return 0.5 * math.sin(x[0]) ** 2 - h * math.cos(x[0] - psi)

    out, theta = [], start
    for h in fields:
        found = minimize(energy, [theta], args=(h,), method="BFGS", options={"gtol": 1e-13})
        theta = float(found.x[0])
        out.append(theta)
    return np.array(out)


def test_first_order_reversal_curves_of_independent_particles():
    """Independent uniaxial particles of two anisotropies (3 and 5 voxels, no exchange, no
    field between them), the field at 10° to their axes: every point of their first-order
    reversal curves is the mean of the branches of Stoner and Wohlfarth that they followed
    (down from the saturation to the reversal field, then back up; to the tolerance), and
    the FORC distribution puts their irreversible switching at their switching fields,
    ``hc`` within half a step and ``hu = 0``, in the ratio of their volumes."""
    from morphogen.homogenization.micromagnetics import reversal_curves

    ms, fields_k = 1e6, {1: 3.1e5, 2: 6.3e5}
    magnets = {p: Ferromagnet(ms, 0.0, anisotropy=0.5 * MU0 * ms * hk)
               for p, hk in fields_k.items()}  # fmt: skip
    phases = np.array([1, 1, 1, 2, 2, 2, 2, 2]).reshape(8, 1, 1)
    psi = math.radians(10.0)
    curves = reversal_curves(image(phases.shape, phases), magnets, 1e6, 20,
                             direction=(math.sin(psi), 0.0, math.cos(psi)), dipolar=False,
                             tol=1e-9)  # fmt: skip
    h = curves.fields
    n = len(h)
    expected = np.full((n, n), np.nan)
    for k in range(n):
        expected[k, : k + 1] = 0.0
        for p, hk in fields_k.items():
            down = _stoner_wohlfarth(h[: k + 1] / hk, psi, 0.0)
            back = _stoner_wohlfarth(h[k::-1] / hk, psi, down[-1])[::-1]
            expected[k, : k + 1] += np.mean(phases == p) * np.cos(back - psi)
    np.testing.assert_allclose(curves.magnetization, expected, atol=1e-7)
    np.testing.assert_allclose(curves.descending, np.diagonal(expected))
    hc, hu, rho = curves.distribution()
    weights = np.nan_to_num(rho * curves.step**2)
    peaks = {}
    for p, hk in fields_k.items():
        switching = hk * (math.cos(psi) ** (2 / 3) + math.sin(psi) ** (2 / 3)) ** -1.5
        cell = np.unravel_index(np.argmin(np.nan_to_num(np.abs(hc - switching) + np.abs(hu),
                                                        nan=np.inf)), hc.shape)  # fmt: skip
        assert abs(hc[cell] - switching) <= 0.5 * curves.step
        assert abs(hu[cell]) < 1e-9 * curves.step
        peaks[p] = weights[cell]
    assert weights.max() in peaks.values()
    assert peaks[1] / peaks[2] == pytest.approx(3.0 / 5.0, rel=0.03)
    assert len(curves.rows()) == n * (n + 1) // 2 and len(curves.states) == n
    with pytest.raises(ValueError, match="steps"):
        reversal_curves(image((2, 1, 1)), {1: COBALT}, 1e6, 1)


def test_the_reversal_curves_in_the_runs(tmp_path):
    """The property reversal_curves of a configuration: the curves and the FORC
    distribution written, the peak of the distribution, the irreversible share and the
    coercive field of the descending branch among the results (and the entries of RVE
    studies); the grid of an amplitude and steps only."""
    import csv

    from morphogen.config import ConfigError, load_config
    from morphogen.pipeline import run

    spec = {"saturation": 1.4e6, "exchange": 3.0e-11, "anisotropy": 4.5e5}
    data = {"model": {"type": "voronoi", "n_cells": 4, "crystal_orientations": True},
            "domain": {"size": 16.0, "periodic": True}, "seed": 2, "voxels": {"shape": 8},
            "homogenization": {"properties": ["reversal_curves"],
                               "materials": {1: {"ferromagnet": spec}},
                               "micromagnetics": {"amplitude": 1.0e6, "steps": 6,
                                                  "length_unit": 1e-9}},
            "outputs": {"directory": str(tmp_path / "out"), "name": "cobalt"}}  # fmt: skip
    out = run(load_config(data, base_dir=tmp_path))
    with open(out / "results.csv", encoding="utf-8", newline="") as stream:
        row = {k: float(v) for k, v in next(csv.DictReader(stream)).items() if v}
    hk = COBALT.anisotropy_field
    assert 0.0 < row["reversal_curves.periodic.coercivity_peak"] < hk
    assert 0.0 < row["reversal_curves.periodic.irreversible"] <= 1.0
    assert 0.0 < row["reversal_curves.periodic.coercivity"] < 1.0e6
    with open(out / "cobalt_0000_reversal_curves_periodic.csv", encoding="utf-8",
              newline="") as stream:  # fmt: skip
        assert len(list(csv.DictReader(stream))) == 7 * 8 // 2
    with open(out / "cobalt_0000_reversal_curves_periodic_distribution.csv",
              encoding="utf-8", newline="") as stream:  # fmt: skip
        cells = list(csv.DictReader(stream))
    assert len(cells) == 6 * 5 // 2 and {"coercive_field", "interaction_field", "rho"} <= set(
        cells[0])  # fmt: skip
    homog = data["homogenization"]
    loop = {**homog["micromagnetics"], "fields": [1e6, 0.0, -1e6]}
    loop.pop("amplitude")
    with pytest.raises(ConfigError, match="amplitude"):
        load_config({**data, "homogenization": {**homog, "micromagnetics": loop}},
                    base_dir=tmp_path)  # fmt: skip
    study = {**data, "model": {"type": "voronoi", "intensity": 1e-3,
                               "crystal_orientations": True},
             "domain": {"periodic": True}, "voxels": {"voxel_size": 2.0},
             "rve": {"sizes": [16.0], "realizations": [1],
                     "properties": ["reversal_curves.coercivity_peak"]}}  # fmt: skip
    assert load_config(study, base_dir=tmp_path).rve.properties == [
        "reversal_curves.coercivity_peak"]  # fmt: skip
