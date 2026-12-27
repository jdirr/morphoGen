"""The law of the dislocations of the slip systems (morphogen.homogenization.dislocations)."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from morphogen.homogenization import Material, NonlinearFFTProblem
from morphogen.homogenization import crystal as cr
from morphogen.homogenization.crystal import CrystalPlasticity
from morphogen.homogenization.dislocations import BOLTZMANN, Dislocations
from morphogen.image import VoxelImage
from morphogen.orientations import euler_to_matrix

LAW = {
    "density": 1e12,
    "burgers": 2.57e-10,
    "storage": 40.0,
    "annihilation": 2.57e-9,
    "shear_modulus": 70e9,
    "shear_slope": -25e6,
    "energy": 2.9e-19,
    "energy_slope": 6.5e-20,
    "energy_exponent": 1.1,
    "frequency": 9.13e13,
    "obstacle_spacing": 5.14e-9,
    "forest": 0.3,
    "segment": 2.0,
    "activation_area": 1.32,
    "temperature": 298.0,
}
CUBIC = (200e3, 130e3, 90e3)
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)]


def crystal(**changes):
    return CrystalPlasticity.from_config({"dislocations": {**LAW, **changes}, "tau0": 5.0})


def arrays(law, euler=(0.0, 0.0, 0.0)):
    ns = law.n_systems
    par = np.zeros((ns, cr.CP_WIDTH))
    par[:, : cr.CP_KIND], par[:, cr.CP_KIND :] = law.params_array(), law.kinds_array()
    normals, directions = law.systems()
    g = euler_to_matrix(np.array([euler]))[0]
    systems = np.ascontiguousarray(np.hstack([directions @ g, normals @ g]))
    from morphogen.homogenization.materials import rotate_stiffness

    c = rotate_stiffness(np.asarray(Material.cubic(*CUBIC).matrix("elastic")), np.array([euler]))
    return systems, par, law.interaction_matrix(), np.ascontiguousarray(c.reshape(6, 6))


def small(law, strains, dt, change=0.0, euler=(0.0, 0.0, 0.0), old=None):
    systems, par, h, c = arrays(law, euler)
    ns = law.n_systems
    old = np.zeros(cr.state_width(ns)) if old is None else old
    work, sig, tan = cr.work_arrays(ns), np.zeros(6), np.zeros((6, 6))
    for eps in strains:
        new = np.zeros_like(old)
        assert cr.cp_small(systems, par, h, ns, c, np.asarray(eps, float), np.zeros(6), dt, old,
                           new, sig, tan, 0, 1.0, work, False, -1, change) == 0  # fmt: skip
        old = new
    return sig.copy(), old, tan.copy()


def test_the_velocity_and_its_inverse():
    law = Dislocations.from_config(LAW)
    x = np.geomspace(1e-3, 5e4, 60)
    for change in (0.0, 400.0, 900.0):
        for density in (1e12, 3e14):
            rate = density * law.burgers * law.velocity(x, density, change)
            assert np.allclose(law.overstress(rate, density, change), x, rtol=1e-9)
    assert law.velocity(-3.0) == 0.0 and law.overstress(0.0) == 0.0


def test_the_velocity_from_its_formulas():
    law = Dislocations.from_config(LAW)
    temp, rho, x = 298.0 + 500.0, 4e13, 60e6
    b, kt = law.burgers, BOLTZMANN * temp
    energy = law.energy + law.energy_slope * (temp / 298.0 - 1.0) ** 1.1
    width = kt / (law.activation_area * law.obstacle_spacing * b**2)
    segment = law.segment / math.sqrt(rho)
    v_th = (2 * law.frequency * segment * b**2 / law.obstacle_spacing**2
            * math.exp(-energy / kt) * math.sinh(x / width))  # fmt: skip
    v_d = b * x / (law.drag * kt / (law.sound_speed * b**2))
    assert law.velocity(60.0, rho, 500.0) == pytest.approx(v_d / (v_d / v_th + 1), rel=1e-12)
    modulus = law.shear_modulus + law.shear_slope * 500.0
    forest = 12 * rho
    assert law.resistance(forest, 500.0) == pytest.approx(
        law.forest * modulus * b * math.sqrt(forest) / 1e6, rel=1e-12)  # fmt: skip


@pytest.mark.parametrize("change", [0.0, 700.0])
def test_a_single_crystal_against_the_rate_equations(change):
    """Uniaxial strain along [100], eight systems slipping alike: the equations of the rates
    integrated by a stiff solver."""
    law = crystal()
    dis = law.dislocations
    rate, end = 1e-3, 0.03
    c11, c12, _ = CUBIC
    m = 1.0 / math.sqrt(6.0)

    def stress(e, ep):  # deviatoric slip: ep along x, -ep/2 along y and z
        s1 = c11 * (e - ep) + 2 * c12 * (0.5 * ep)
        s2 = c12 * (e - ep) + (c11 + c12) * 0.5 * ep
        return s1, s2

    def rhs(t, y):
        ep, active, idle = y[0], y[1], 1.0
        s1, s2 = stress(rate * t, ep)
        tau = (s1 - s2) * m
        forest = (8 * active + 4 * idle) * dis.density
        over = tau - 5.0 - dis.resistance(forest, change)
        slip = active * dis.density * dis.burgers * float(dis.velocity(over, active * dis.density,
                                                                      change))  # fmt: skip
        grow = math.sqrt(forest) / dis.storage - 2 * dis.annihilation * active * dis.density
        return [8 * m * slip, grow / dis.burgers * slip / dis.density]

    times = np.array([0.005, 0.015, 0.03]) / rate
    exact = solve_ivp(rhs, (0, end / rate), [0.0, 1.0], method="LSODA", rtol=1e-9, atol=1e-12,
                      t_eval=times)  # fmt: skip
    steps = 600
    sig, state, _ = small(law, [[end * k / steps, 0, 0, 0, 0, 0] for k in range(1, steps + 1)],
                          end / rate / steps, change)  # fmt: skip
    s1, s2 = stress(end, exact.y[0, -1])
    assert sig[0] - sig[1] == pytest.approx(s1 - s2, rel=2e-3)
    ratios = np.sort(1.0 + state[cr.CP_ALPHA + 12 : cr.CP_ALPHA + 24])
    assert np.allclose(ratios[:4], 1.0, atol=1e-12)
    assert np.allclose(ratios[4:], exact.y[1, -1], rtol=3e-3)


def test_the_density_saturates():
    law = crystal(storage=10.0, annihilation=2e-8)
    big = [[0.02 * k, -0.01 * k, -0.01 * k, 0, 0, 0] for k in range(1, 200)]
    _, state, _ = small(law, big, 1.0)
    ratio = 1.0 + state[cr.CP_ALPHA + 12 : cr.CP_ALPHA + 24]
    active = ratio[np.abs(state[cr.CP_ALPHA : cr.CP_ALPHA + 12]) > 1e-3]
    dis = law.dislocations
    # storage balances annihilation: sqrt(sum of the forest) / K = 2 y_c rho
    forest = ratio.sum() * dis.density
    assert np.allclose(math.sqrt(forest) / dis.storage / (2 * dis.annihilation),
                       active * dis.density, rtol=1e-6)  # fmt: skip
    assert dis.saturation(12.0) == pytest.approx(12.0 / (2 * 2e-8 * 10.0) ** 2)


@pytest.mark.parametrize("change", [0.0, 600.0])
def test_the_tangent_of_small_strains(change):
    law, euler, dt = crystal(), (20.0, 35.0, 50.0), 0.5
    start = [[2e-3 * k, -1e-3 * k, -0.8e-3 * k, 4e-4 * k, 0, 3e-4 * k] for k in range(1, 6)]
    _, old, _ = small(law, start, dt, change, euler)
    eps = 1.15 * np.array(start[-1])
    _, _, tangent = small(law, [eps], dt, change, euler, old)
    step, found = 1e-7, np.zeros((6, 6))
    for j in range(6):
        d = np.zeros(6)
        d[j] = step
        plus, _, _ = small(law, [eps + d], dt, change, euler, old)
        minus, _, _ = small(law, [eps - d], dt, change, euler, old)
        found[:, j] = (plus - minus) / (2 * step)
    assert np.abs(found - tangent).max() < 1e-5 * np.abs(tangent).max()


def test_the_tangent_of_finite_strains():
    law, euler, dt = crystal(), (20.0, 35.0, 50.0), 0.5
    systems, par, h, c = arrays(law, euler)
    ns = law.n_systems

    def step(grad, old):
        new, stress, tan = np.zeros_like(old), np.zeros(9), np.zeros((9, 9))
        assert cr.cp_finite(systems, par, h, ns, c, grad, np.zeros(6), dt, old, new, stress, tan,
                            0, 1.0, cr.work_arrays(ns), 300.0) == 0  # fmt: skip
        return stress, tan, new

    grad = np.array([0.02, 0.003, 0, 0.001, -0.009, 0, 0.002, 0, -0.01])
    old = np.zeros(cr.state_width(ns, True))
    for k in range(1, 5):
        _, _, old = step(grad * k / 4, old)
    end = 1.2 * grad
    _, tangent, _ = step(end, old)
    found, eps = np.zeros((9, 9)), 1e-7
    for j in range(9):
        d = np.zeros(9)
        d[j] = eps
        found[:, j] = (step(end + d, old)[0] - step(end - d, old)[0]) / (2 * eps)
    assert np.abs(found - tangent).max() < 1e-5 * np.abs(tangent).max()


def test_a_polycrystal_is_softer_when_hot():
    """A laminate of two crystals along a path: the temperature of the path reaches the law."""
    from helpers import laminate_path

    material = Material.cubic(*CUBIC)
    from dataclasses import replace

    crystals = [replace(material, crystal_plasticity=crystal()) for _ in range(2)]
    out = []
    for change in (0.0, 700.0):
        path = {"times": [0, 1, 21], "increments": [1, 20], "strain": {"11": [0, 0, 0.02]},
                "temperature": [0, change, change]}  # fmt: skip
        out.append(laminate_path(crystals, [0.5, 0.5], path)[1][-1][0])
    assert 0.4 * out[0] < out[1] < 0.95 * out[0]


def test_the_size_of_the_grains_adds_to_the_friction():
    """Grains as long in all directions: each system resists by as much more (theory §353)."""
    image = VoxelImage(np.zeros((6, 6, 6), dtype=np.uint8), spacing=(1.0,) * 3)
    euler = np.random.default_rng(2).uniform(0.0, 90.0, (8, 3))
    grains = np.kron(np.arange(8).reshape(2, 2, 2), np.ones((3, 3, 3), dtype=int))
    path = {"times": [0, 10], "increments": 4, "strain": {"33": 0.01}}

    def stress(**spec):
        laws = {"dislocations": LAW, "tau0": 5.0, **spec}
        alloy = Material.from_config({"cubic": list(CUBIC), "crystal_plasticity": laws})
        problem = NonlinearFFTProblem(image, {0: alloy}, grains=grains, orientations=euler)
        return problem.run(path).stress[:, 2]

    sized = stress(hall_petch={"k": 100.0, "lengths": [25.0, 25.0, 25.0]})
    assert np.allclose(sized, stress(tau0=25.0), rtol=1e-6)
    assert sized[-1] > 1.03 * stress()[-1]
    # longer one way than another: not the same for all the systems
    long = stress(hall_petch={"k": 100.0, "lengths": [10.0, 25.0, 60.0]})
    assert not np.allclose(sized[-1], long[-1], rtol=1e-3)
    spec = {"dislocations": LAW, "hall_petch": {"k": 100.0, "lengths": [25.0, 25.0, 60.0]}}
    law = CrystalPlasticity.from_config(spec)
    assert CrystalPlasticity.from_config(law.to_config()) == law


def test_the_configuration():
    law = crystal()
    again = CrystalPlasticity.from_config(law.to_config())
    assert again == law and law.extended and law.field_names == ("dislocation_density",)
    fields = law.point_fields(np.zeros((3, 12)))
    assert np.allclose(fields["dislocation_density"], 12e12)
    bad = [
        {"dislocations": LAW, "Q": 3.0},
        {"dislocations": {**LAW, "density": 0.0}},
        {"dislocations": {**LAW, "colour": 1.0}},
        {"dislocations": {"density": 1e12}},
        {"dislocations": LAW, "twins": ["twin111"]},
        {"dislocations": 3.0},
    ]
    for spec in bad:
        with pytest.raises(ValueError, match=r"crystal_plasticity|dislocations"):
            CrystalPlasticity.from_config(spec)
