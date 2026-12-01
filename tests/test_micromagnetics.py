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
