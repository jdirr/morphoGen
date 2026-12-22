"""Behaviours assembled from bricks (morphogen.behaviours): their integration against the
native laws and the closed forms of the rheological networks, their tests of a material
point, and the identification of their parameters and of the bricks themselves."""

import json
import math
import re

import numpy as np
import pytest

from morphogen.behaviours import (
    ArmstrongFrederick,
    Behaviour,
    BurletCailletaud,
    DoubleNorton,
    DragHardening,
    DruckerPrager,
    EvolvingRecovery,
    Experiment,
    Garofalo,
    Isotropic,
    Kelvin,
    Linear,
    Mechanism,
    Norton,
    NortonExp,
    OhnoWang,
    Prager,
    ShearBulk,
    Table,
    Voce,
    calibrate,
    creep,
    cyclic,
    discover,
    history,
    relaxation,
    tension,
)
from morphogen.behaviours import calibration as cb
from morphogen.behaviours import experiments as ex
from morphogen.behaviours import rheology as rh
from morphogen.behaviours.points import BrickLaw
from morphogen.homogenization import LoadingPath, Material, simulate_point

CHABOCHE = {
    "yield": 250,
    "hardening": 500,
    "isotropic": [{"Q": 100, "b": 10}],
    "kinematic": [{"C": 50e3, "D": 400}],
    "norton": {"K": 100, "n": 8},
}


def chaboche() -> Behaviour:
    return Behaviour.chain(Isotropic(200e3, 0.3), [
        Mechanism(250, flow=Norton(100, 8), isotropic=[Linear(500), Voce(100, 10)],
                  kinematic=[ArmstrongFrederick(50e3, 400)])])  # fmt: skip


def uniaxial(law, times, values, *, control="strain", steps=1, temperature=None):
    """The strains, stresses and status at the points of a history of the component 11."""
    e = Experiment(tuple(times), tuple(values), control, "11", temperature=temperature,
                   substeps=steps)  # fmt: skip
    strains, stresses, _, status = e.simulate(law)
    return strains[0], stresses[0], int(status[0])


# -- against the native laws -----------------------------------------------------------


@pytest.mark.parametrize("kinematics", ["small", "finite"])
def test_bricks_follow_the_native_plasticity(kinematics):
    native = Material(young=200e3, poisson=0.3, plasticity=CHABOCHE)
    bricks = Material(bricks=chaboche())
    assert (bricks.young, bricks.poisson) == (200e3, 0.3)
    path = LoadingPath.parse("t=0,10,30,50 n=20,40,40 E11=0,0.02,-0.02,0.02 S22=0")
    a = simulate_point(native, path, kinematics=kinematics)
    b = simulate_point(bricks, path, kinematics=kinematics)
    assert np.abs(a.stress - b.stress).max() < 1e-7 * np.abs(a.stress).max()
    assert np.abs(a.plastic - b.plastic).max() < 1e-9


def test_bricks_follow_hill_and_multiaxial_paths():
    hill = {"11": 1.0, "22": 1.3, "33": 0.8, "12": 1.4, "23": 1.0, "31": 0.9}
    native = Material(young=200e3, poisson=0.3, plasticity={
        "yield": 250, "isotropic": [{"Q": 100, "b": 10}], "hill": hill})  # fmt: skip
    from morphogen.behaviours import Hill

    law = Behaviour.chain(Isotropic(200e3, 0.3), [
        Mechanism(250, criterion=Hill(1.0, 1.3, 0.8, 1.4, 1.0, 0.9),
                  isotropic=[Voce(100, 10)])])  # fmt: skip
    path = LoadingPath.parse("t=0,1,2 n=20,20 E11=0,0.01,0.012 E12=0,0.004,0.01")
    a = simulate_point(native, path)
    b = simulate_point(Material(bricks=law), path)
    assert np.abs(a.stress - b.stress).max() < 1e-7 * np.abs(a.stress).max()


def test_material_of_bricks_from_its_configuration():
    spec = {"elasticity": {"young": 200e3, "poisson": 0.3}, "mechanisms": [{
        "yield": 250, "flow": {"norton": {"K": 100, "n": 8}},
        "isotropic": [{"linear": {"H": 500}}, {"voce": {"Q": 100, "b": 10}}],
        "kinematic": [{"armstrong_frederick": {"C": 50e3, "D": 400}}]}]}  # fmt: skip
    m = Material.from_config({"bricks": spec})
    assert m.young == 200e3 and m.poisson == 0.3 and m.nonlinear
    assert Material.from_config(m.to_config()).to_config() == m.to_config()
    assert Behaviour.from_config(spec) == chaboche()
    with pytest.raises(ValueError, match="bricks"):
        Material(young=100e3, poisson=0.3, bricks=spec)  # another elasticity
    with pytest.raises(ValueError):
        Material(bricks=spec, plasticity=CHABOCHE)  # two behaviours


def test_consistent_tangent():
    law = BrickLaw(chaboche())
    e_old = np.zeros((1, 6))
    h_old = np.zeros((1, law.n_state))
    e_new = np.array([[0.004, -0.001, -0.001, 0.0005, 0.0, 0.001]])
    _, c, _ = law.step(e_new, e_old, h_old, 1.0)
    fd = np.zeros((6, 6))
    for j in range(6):
        d = np.zeros((1, 6))
        d[0, j] = 1e-8
        sp, _, _ = law.step(e_new + d, e_old, h_old, 1.0)
        sm, _, _ = law.step(e_new - d, e_old, h_old, 1.0)
        fd[:, j] = (sp - sm)[0] / 2e-8
    assert np.abs(c[0] - fd).max() < 1e-5 * np.abs(fd).max()
    assert not law.symmetric  # the dynamic recovery of the backstress


# -- special cases of the bricks --------------------------------------------------------


def test_backstresses_that_reduce_to_armstrong_frederick():
    af = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(200, kinematic=[
        ArmstrongFrederick(40e3, 300)])])  # fmt: skip
    ow = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(200, kinematic=[
        OhnoWang(40e3, 300, 0.0)])])  # fmt: skip
    bc = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(200, kinematic=[
        BurletCailletaud(40e3, 300, 1.0)])])  # fmt: skip
    test = cyclic(0.01, 1e-3, cycles=2, points=6)
    ref = test.run(af).response
    for law in (ow, bc):
        assert np.abs(test.run(law).response - ref).max() < 1e-8 * np.abs(ref).max()
    # saturation of Armstrong-Frederick's backstress at C / D in a long tension
    _, s, status = uniaxial(af, [0, 1], [0, 0.2], steps=400)
    assert status == 0 and s[-1, 0] == pytest.approx(200 + 40e3 / 300, rel=1e-6)


def test_prager_and_drucker_prager():
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, kinematic=[Prager(2e3)])])
    _, s, _ = uniaxial(law, [0, 1], [0, 0.01], steps=20)
    assert s[-1, 0] == pytest.approx(270 / 1.01, rel=1e-10)  # sigma = R0 + C eps_p
    dp = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(100, criterion=DruckerPrager(0.2))])
    for sign, expected in ((1.0, 100 / 1.2), (-1.0, -100 / 0.8)):
        _, s, status = uniaxial(dp, [0, 1], [0, sign * 0.005], steps=20)
        assert status == 0 and s[-1, 0] == pytest.approx(expected, rel=1e-8)


def test_static_recovery_of_a_backstress():
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(200, kinematic=[
        ArmstrongFrederick(40e3, 300, M=2e6)])])  # fmt: skip
    e = Experiment((0, 1, 101), (0, 0.01, 0.01), "strain", substeps=50)
    _, stresses, states, status = e.simulate(law)
    assert status[0] == 0
    x = states[0, :, law.compile().slots["b1.m1.X1"][0]]
    assert 0 < x[-1] < 0.5 * x[1]  # the backstress recovers in the hold
    assert stresses[0, -1, 0] < stresses[0, 1, 0]


def test_static_recovery_of_the_backstrain():
    """Chaboche's static recovery written on the backstrain ``alpha = 3/2 X / C``: ``dX/dt =
    - C (J(X) / M)^m X / J(X)`` while nothing flows; for ``m = 1``, a step of implicit Euler
    divides ``X`` by ``1 + dt C / M``."""
    c, big_m, steps = 40e3, 4e6, 2000
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(200, kinematic=[
        ArmstrongFrederick(c, 300, M=big_m)])])  # fmt: skip
    e = Experiment((0, 1, 2, 102), (0, 300, 0, 0), "stress", substeps=steps)
    _, stresses, states, status = e.simulate(law)
    assert status[0] == 0 and abs(stresses[0, 3, 0]) < 1e-6
    x = states[0, :, law.compile().slots["b1.m1.X1"][0]]
    assert 50 < x[2] < 200  # below R0: no flow at rest
    expected = (1.0 + 100.0 / steps * c / big_m) ** -steps
    assert x[3] / x[2] == pytest.approx(expected, rel=1e-8)


def test_a_limit_load_is_not_passed():
    """Beyond the limit load of a perfect plasticity a prescribed stress has no solution:
    the test fails (its status), it returns no diverged strain."""
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(100)])
    _, _, status = uniaxial(law, [0, 1], [0, 101], control="stress", steps=20)
    assert status != 0
    e, s, status = uniaxial(law, [0, 1], [0, 99], control="stress", steps=20)
    assert status == 0 and s[-1, 0] == pytest.approx(99) and e[-1, 0] == pytest.approx(99 / 200e3)


def test_an_evolving_recovery_scales_the_dynamic_recovery():
    c, d = 40e3, 400.0
    af = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(100, kinematic=[
        ArmstrongFrederick(c, d)])])  # fmt: skip
    _, s_af, _ = uniaxial(af, [0, 1, 2], [0, 0.01, -0.01], steps=100)
    for phi_inf, omega, top in ((1.0, 50.0, c / d), (0.5, 0.0, c / d), (0.5, 2e3, 2 * c / d)):
        law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(100, kinematic=[
            EvolvingRecovery(c, d, phi_inf, omega)])])  # fmt: skip
        _, s, status = uniaxial(law, [0, 1], [0, 0.1], steps=400)
        assert status == 0 and s[-1, 0] == pytest.approx(100 + top, rel=1e-6)
        if phi_inf == 1.0 or omega == 0.0:  # phi = 1: Armstrong-Frederick's
            _, s2, _ = uniaxial(law, [0, 1, 2], [0, 0.01, -0.01], steps=100)
            assert np.allclose(s2, s_af, rtol=1e-10, atol=1e-8)


def test_a_table_saturates_after_its_last_point():
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(100, isotropic=[
        Table([(0, 0), (0.005, 30), (0.01, 50)])])])  # fmt: skip
    _, s, status = uniaxial(law, [0, 1, 2], [0, 0.0075 + 140 / 200e3, 0.05], steps=100)
    assert status == 0
    assert s[1, 0] == pytest.approx(140, rel=1e-9)  # between two points: linear
    assert s[-1, 0] == pytest.approx(150, rel=1e-9)  # after the last one: R = 50


@pytest.mark.parametrize("flow, rate", [
    (Norton(100, 5), (60 / 100) ** 5),
    (Garofalo(100, 2, 1e-4, 1), 1e-4 * math.sinh(60 / 100) ** 2),
    (DoubleNorton(100, 5, 300, 1), (60 / 100) ** 5 + 60 / 300),
    (NortonExp(100, 3, 0.5), (60 / 100) ** 3 * math.exp(0.5 * (60 / 100) ** 4)),
    (DragHardening(100, 0, 0, 3, 0.5), (60 / 100) ** 3 * math.exp(0.5 * (60 / 100) ** 4)),
    (DragHardening(100, 100, 1e4, 3), (60 / 200) ** 3),  # K saturated at K0 + Q
])  # fmt: skip
def test_steady_creep_of_the_flows(flow, rate):
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(0.0, flow=flow)])
    e, _, status = uniaxial(law, [0, 1e-3, 10, 20], [0, 60, 60, 60], control="stress")
    assert status == 0
    slope = (e[-1, 0] - e[-2, 0]) / 10.0
    assert slope == pytest.approx(rate, rel=1e-6)


def test_free_thermal_expansion():
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250)], expansion=1.2e-5)
    e, s, status = uniaxial(law, [0, 1], [0, 0], control="stress", temperature=[0, 100])
    assert status == 0 and np.abs(s).max() < 1e-6
    assert e[-1, 0] == pytest.approx(1.2e-3, rel=1e-10)
    assert e[-1, 1] == pytest.approx(1.2e-3, rel=1e-10)


# -- rheology ---------------------------------------------------------------------------


def test_maxwell_relaxation_is_exact():
    young, eta, n = 3e3, 1e5, 50
    law = rh.behaviour(f"spring({young}) - dashpot({eta})")
    eps = np.concatenate([np.linspace(0, 0.01, n + 1), np.full(n, 0.01)])
    ts = np.concatenate([np.linspace(0, 1, n + 1), np.linspace(1, 101, n + 1)[1:]])
    _, s, _ = uniaxial(law, ts, eps)
    sig = [0.0]  # the implicit Euler steps of the formula
    for i in range(1, len(eps)):
        dt = ts[i] - ts[i - 1]
        sig.append((sig[-1] + young * (eps[i] - eps[i - 1])) / (1 + young * dt / eta))
    assert np.abs(s[:, 0] - sig).max() < 1e-9 * max(sig)
    assert np.abs(s[:, 1]).max() < 1e-9 * max(sig)  # uniaxial stress


def test_burgers_creep_is_exact():
    e1, eta1, e2, eta2, stress = 3e3, 1e6, 1e3, 1e4, 10.0
    law = rh.behaviour(f"spring({e1}) - dashpot({eta1}) - (spring({e2}) | dashpot({eta2}))")
    ts = np.concatenate([[0.0], np.linspace(1e-6, 100, 41)])
    e, _, status = uniaxial(law, ts, np.where(ts > 0, stress, 0.0), control="stress")
    viscous = delayed = 0.0
    out = [0.0]  # the implicit Euler steps of the formula
    for i in range(1, len(ts)):
        dt = ts[i] - ts[i - 1]
        viscous += dt * stress / eta1
        delayed = (delayed + dt * stress / eta2) / (1 + e2 * dt / eta2)
        out.append(stress / e1 + viscous + delayed)
    assert status == 0 and np.abs(e[:, 0] - out).max() < 1e-9 * max(out)


def test_kelvin_voigt_and_iwan():
    kv = rh.behaviour("spring(3e3) | dashpot(1e5)")
    e, s, _ = uniaxial(kv, np.linspace(0, 10, 11), np.linspace(0, 0.01, 11))
    assert np.abs(s[1:, 0] - (3e3 * e[1:, 0] + 1e5 * 1e-3)).max() < 1e-8
    iwan = rh.behaviour("spring(200e3) - (slider(80) | spring(5e4)) - (slider(160) | spring(1e4))")
    e, s, status = uniaxial(iwan, np.linspace(0, 1, 61), np.linspace(0, 300, 61),
                            control="stress")  # fmt: skip
    sig = s[:, 0]
    ref = sig / 200e3 + np.maximum(sig - 80, 0) / 5e4 + np.maximum(sig - 160, 0) / 1e4
    assert status == 0 and np.abs(e[:, 0] - ref).max() < 1e-10


def test_rheological_formulas():
    text = "spring(3e3) - dashpot(1e6) - (spring(1e3) | dashpot(1e4))"
    net = rh.parse(text)
    assert rh.parse(rh.formula(net)) == net
    law = Behaviour.from_formula(text)
    assert law == Behaviour.from_config({"rheology": text})
    assert [k.young for k in law.chains[0].kelvin] == [0.0, 1e3]
    assert rh.parse(rh.formula(rh.network(law))) == rh.parse(rh.formula(net))
    bingham = rh.behaviour("spring(200e3) - (slider(100) | dashpot(1e3))")
    (m,) = bingham.mechanisms
    assert m.yield_stress == 100 and isinstance(m.flow, Norton) and m.flow.n == 1
    prager = rh.behaviour("spring(200e3) - (slider(250) | spring(2e3))")
    assert prager.mechanisms[0].kinematic == (Prager(2e3),)
    assert "<svg" in rh.svg(text, title="Burgers") and "<svg" in rh.svg(chaboche())
    widths = [float(re.search(r'width="([\d.]+)"', rh.svg(text, scale=k)).group(1)) for k in (1, 2)]
    assert abs(widths[1] - 2 * widths[0]) <= 1  # drawn larger on a page
    # the formula of a network builds it back; that of Chaboche's model is a skeleton
    for law in (Behaviour.from_formula(text), bingham, prager):
        exact = rh.exact_formula(law)
        assert exact is not None and rh.behaviour(exact, poisson=0.3).parameters() == \
            pytest.approx(law.parameters())  # fmt: skip
    assert rh.exact_formula(chaboche()) is None
    with pytest.raises(ValueError, match="element"):
        rh.parse("spring(1) - piston(2)")
    with pytest.raises(ValueError, match="spring"):
        rh.behaviour("dashpot(1e3)")


@pytest.mark.parametrize(
    ("text", "fluid"),
    [
        ("spring(3e3) - dashpot(1e7)", True),
        ("spring(3.2e3) - dashpot(2e7) - (spring(1.2e3) | dashpot(1.5e5))", True),
        ("spring(1e3) | spring(2e3) - dashpot(1e4)", False),
        ("spring(3e3) - (spring(1e3) | dashpot(1e5)) - (spring(2e3) | dashpot(1e3))", False),
    ],
)
def test_prony_series_of_the_networks(text, fluid):
    """The Prony series of a network of springs and dashpots (the zeros of the compliance
    of each chain): its instantaneous moduli those of the network, no long-term modulus
    with a dashpot in series, and its generalized Maxwell model of bricks responds as the
    network in creep and in relaxation."""
    law = Behaviour.from_formula(text)
    series = rh.prony(law)
    young, poisson = law.elastic_constants()
    assert series.shear_0 == pytest.approx(young / (2 * (1 + poisson)), rel=1e-12)
    assert series.bulk_0 == pytest.approx(young / (3 * (1 - 2 * poisson)), rel=1e-12)
    assert (series.shear_inf == 0.0 and series.bulk_inf == 0.0) == fluid
    g, _ = series.relaxation([0.0, 1e12])
    assert g[0] == pytest.approx(series.shear_0) and g[1] == pytest.approx(series.shear_inf)
    maxwell = series.behaviour()
    assert all(isinstance(c.elasticity, ShearBulk) for c in maxwell.chains)
    for test in (relaxation(0.01, 2e3, points=30), creep(30.0, 2e3, points=30)):
        a, b = test.run(law).response, test.run(maxwell).response
        assert np.abs(a - b).max() < 1e-8 * np.abs(a).max(), test.kind
    with pytest.raises(ValueError, match="mechanism"):
        rh.prony(chaboche())


def test_shear_and_bulk_moduli():
    """The elasticity ShearBulk is the isotropic one of the same moduli, and either may
    be zero (a branch of the deviator or of the volume alone)."""
    e, nu = 200e3, 0.3
    g, k = e / (2 * (1 + nu)), e / (3 * (1 - 2 * nu))
    assert np.allclose(ShearBulk(g, k).stiffness(), Isotropic(e, nu).stiffness(), rtol=1e-12)
    law = Behaviour.chain(ShearBulk(g, k), [Mechanism(250.0)])
    assert Behaviour.from_config(law.to_config()) == law
    assert law.elastic_constants() == pytest.approx((e, nu), rel=1e-12)
    deviator = ShearBulk(g, 0.0).stiffness()
    assert np.allclose(deviator @ [1, 1, 1, 0, 0, 0], 0.0)
    with pytest.raises(ValueError):
        ShearBulk(0.0, 0.0)


def test_parameters_of_a_behaviour():
    law = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, flow=Norton(100, 8))],
                          kelvin=[Kelvin(1e5, 1e7)])  # fmt: skip
    p = law.parameters()
    assert p["E"] == 200e3 and p["R0"] == 250 and p["K"] == 100 and p["Ek1"] == 1e5
    other = law.with_parameters({"R0": 300.0, "n": 5.0})
    assert other.mechanisms[0].yield_stress == 300.0 and other.mechanisms[0].flow.n == 5.0
    assert Behaviour.from_config(other.to_config()) == other
    assert law.describe()[0].startswith("elasticity")


# -- tests of a material point ---------------------------------------------------------------


def test_wrong_bricks_and_tests_are_named():
    """What a file or the command line gives: a wrong name or value is told, with its place."""
    elastic = {"young": 200e3, "poisson": 0.3}
    for spec, message in (
        ({"elasticity": {"young": None}}, "elasticity.young: expected a number, got None"),
        ({"elasticity": {"cubic": [200, 100]}}, "elasticity.cubic: C11, C12 and C44"),
        ({"elasticity": {"stiffness": [[1, 2], [3]]}}, "elasticity.stiffness: expected numbers"),
        ({"mechanisms": True}, "mechanisms: a list"),
        ({"mechanisms": [{"yield": "high"}]}, "mechanism.yield: expected a number"),
        (
            {"mechanisms": [{"flow": {"norton": {"K": 100, "m": 8}}}]},
            r"norton: unknown keys \['m'\]",
        ),
        ({"mechanisms": [{"flow": {"norton": {"K": 100}}}]}, "flow.norton: n missing"),
        ({"mechanisms": [{"flow": {"norton": {"K": 100, "n": None}}}]}, "norton.n: expected a"),
        ({"mechanisms": [{"isotropic": {"table": {}}}]}, "isotropic.table: expected numbers"),
        ({"kelvin": [{"young": 1e3, "viscosity": [1]}]}, "kelvin.viscosity: expected a number"),
        ({"branches": [{"dashpot": True}]}, "dashpot.viscosity: expected a number, got True"),
        ({"expansion": "x"}, "bricks.expansion: expected a number"),
    ):
        with pytest.raises(ValueError, match=message):
            Behaviour.from_config({"elasticity": elastic, **spec})
    path = {"times": [0, 1, 2], "values": [0, 0.01, 0.02]}
    for spec, message in (
        (5, "experiment: a mapping, or the name of a file"),
        ({"tension": {"stran": 0.05}}, r"experiment.tension: unknown keys \['stran'\]"),
        ({"tension": {"points": 7.5}}, "experiment.tension.points: expected an integer"),
        ({"creep": {"stress": 100}}, "experiment.creep: duration missing"),
        ({"creep": {"stress": 100, "duration": None}}, "creep.duration: expected a number"),
        ({"tensio": {}}, r"experiment: unknown keys \['tensio'\]"),
        ({**path, "values": [0, None, 0.02]}, "experiment.values: expected numbers"),
        ({**path, "weight": "heavy"}, "experiment.weight: expected a number"),
        ({"file": "t.csv", "rat": 1e-3}, r"experiment: unknown keys \['rat'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            Experiment.from_config(spec)
    test = Experiment.from_config({**path, "measured": [0, None, 300], "component": 22})
    assert test.component == "22" and np.isnan(test.measured[1])
    assert Experiment.from_config({"tension": {"strain": "0.02", "rate": None}}) == tension(0.02)


def test_experiments_and_their_files(tmp_path):
    law = chaboche()
    t = tension(0.02, 1e-3, points=20)
    r = t.run(law)
    assert not r.failed and r.response[-1] > 250 and r.plastic[-1] > 0.01
    data = t.with_measured(r.response)
    back = Experiment.from_csv(data.to_csv(tmp_path / "t.csv"), kind="tension")
    assert np.allclose(back.values, data.values) and np.allclose(back.measured, data.measured)
    assert Experiment.from_config(data.to_config()) == data
    # a file without times, strains in percent, separated by semicolons
    (tmp_path / "curve.txt").write_text(
        "Strain (%); Stress (MPa)\n0;0\n0.1;200\n0.5;300\n1.0;320\n", encoding="utf-8"
    )
    c = Experiment.from_csv(tmp_path / "curve.txt", rate=1e-3, scale_strain=0.01)
    assert c.kind == "tension" and c.values[-1] == pytest.approx(0.01)
    assert c.times[-1] == pytest.approx(10.0)
    assert Experiment.from_config({"creep": {"stress": 100, "duration": 1e3}}).kind == "creep"
    # a history that does not start from the natural state gets one
    h = history([1, 2], strain=[0.001, 0.002])
    assert h.times[0] == 0 and h.values[0] == 0
    with pytest.raises(ValueError):
        Experiment((0, 1, 1), (0, 1, 2))
    creep_test = creep(100, 1e3, points=10)
    relax_test = relaxation(0.005, 1e3, points=10)
    _, y, xl, yl = creep_test.run(law).axes()
    assert xl == "time" and yl.startswith("strain") and np.all(np.diff(y) >= -1e-12)
    _, y, _, yl = relax_test.run(law).axes()
    assert yl.startswith("stress") and y[-1] < y[1]


# -- identification -----------------------------------------------------------------------


def synthetic(truth, tests, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in tests:
        r = t.run(truth).response
        out.append(t.with_measured(r * (1 + noise * rng.standard_normal(r.size))))
    return out


def test_calibration_recovers_the_parameters():
    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, isotropic=[Voce(120, 12)])])
    data = synthetic(truth, [tension(0.04, 1e-3, points=30)])
    start = truth.with_parameters({"R0": 200.0, "Q1": 80.0, "b1": 30.0})
    fit = calibrate(start, data, free=["R0", "Q1", "b1"])
    assert fit.success and fit.error < 1e-6 < fit.initial_error
    for name, value in {"R0": 250, "Q1": 120, "b1": 12}.items():
        assert fit.values[name] == pytest.approx(value, rel=1e-4)
    assert "R0" in fit.table() and fit.summary()["values"]["Q1"] == fit.values["Q1"]
    assert all(math.isfinite(fit.criterion(c)) for c in ("bic", "aic", "aicc"))
    with pytest.raises(ValueError, match="unknown"):
        calibrate(start, data, free=["X9"])


def test_calibration_of_a_viscoplastic_law_on_several_tests():
    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(
        250, flow=Norton(120, 6), isotropic=[Voce(120, 12)],
        kinematic=[ArmstrongFrederick(40e3, 350)])])  # fmt: skip
    tests = [tension(0.03, 1e-3, points=30), tension(0.03, 1e-1, points=30),
             cyclic(0.008, 1e-3, cycles=2, points=6)]  # fmt: skip
    data = synthetic(truth, tests, noise=0.002)
    start = truth.with_parameters({"R0": 200.0, "K": 60.0, "n": 4.0, "Q1": 60.0, "b1": 30.0,
                                   "C1": 20e3, "D1": 200.0})  # fmt: skip
    fit = calibrate(start, data, free=["R0", "K", "n", "Q1", "b1", "C1", "D1"])
    assert fit.error < 0.004 and fit.error < 0.05 * fit.initial_error
    assert fit.values["C1"] / fit.values["D1"] == pytest.approx(40e3 / 350, rel=0.05)
    assert np.all(np.abs(fit.correlation) <= 1 + 1e-9)


@pytest.mark.parametrize("method", ["nelder_mead", "evolution"])
def test_the_optimizers_of_the_calibration(method):
    """The simplex of Nelder and Mead and the differential evolution (its best polished by
    the trust region) find a Norton flow from far away."""
    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(0.0, flow=Norton(300.0, 5.0))])
    data = synthetic(truth, [creep(s, 1000.0, points=20) for s in (150.0, 250.0)])
    start = truth.with_parameters({"K": 1000.0, "n": 2.0})
    fit = calibrate(start, data, free=["K", "n"], method=method,
                    max_evaluations=300 if method == "evolution" else None)  # fmt: skip
    assert fit.values["K"] == pytest.approx(300.0, rel=1e-4)
    assert fit.values["n"] == pytest.approx(5.0, rel=1e-4)
    assert fit.method == method and fit.summary()["method"] == method
    assert method.replace("_", " ") in fit.table()
    with pytest.raises(ValueError, match="method"):
        calibrate(start, data, free=["K"], method="newton")


def test_discovery_of_the_bricks():
    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, isotropic=[Voce(120, 12)])])
    data = synthetic(truth, [tension(0.04, 1e-3, points=30)], noise=0.002)
    hints = cb.Hints.of(data)
    assert not hints.timed and hints.young == pytest.approx(200e3, rel=0.02)
    found = discover(data, moves=["plasticity", "linear", "voce"], max_rounds=3)
    assert cb.structure(found.law) == "elastic + mechanism(R0, voce)"
    # the signature of an assembly: the same for its bricks in any order
    burgers = "spring(3e3) - dashpot(1e6) - (spring(1e3) | dashpot(1e4))"
    swapped = "spring(3e3) - (spring(1e3) | dashpot(1e4)) - dashpot(1e6)"
    assert cb.structure(Behaviour.from_formula(burgers)) == "elastic + dashpot + kelvin"
    assert cb.structure(Behaviour.from_formula(swapped)) == "elastic + dashpot + kelvin"
    assert found.best.error < 0.005 and "voce" in found.table()
    assert found.summary()["assembly"] == "elastic + mechanism(R0, voce)"
    held = ex.creep(10.0, 100.0, points=10)
    assert cb.Hints.of([held.with_measured(np.linspace(0, 1e-3, held.n_points))]).timed


def test_plot_of_a_calibration(tmp_path):
    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, isotropic=[Voce(120, 12)])])
    data = synthetic(truth, [tension(0.02, 1e-3, points=10), creep(300, 100.0, points=8)])
    fit = calibrate(truth, data, free=["R0"], max_evaluations=5)
    cb.plot(fit, tmp_path / "fit.png", title="Voce")
    assert (tmp_path / "fit.png").stat().st_size > 1000


# -- the command line ---------------------------------------------------------------------


def test_command_line(tmp_path, capsys):
    from morphogen.cli import main

    truth = Behaviour.chain(Isotropic(200e3, 0.3), [Mechanism(250, isotropic=[Voce(120, 12)])])
    (data,) = synthetic(truth, [tension(0.04, 1e-3, points=30)], noise=0.002)
    data.to_csv(tmp_path / "tension.csv")
    start = tmp_path / "start.yaml"
    main(["behaviour", "export", "spring(200e3) - slider(200)", "-o", str(start)])
    assert main(["behaviour", "show", str(start)]) == 0
    assert "spring(200000) - slider(200)" in capsys.readouterr().out
    assert (
        main(
            [
                "behaviour",
                "run",
                str(start),
                "--test",
                "tension:strain=0.01,rate=1e-3",
                "--test",
                "creep:stress=150,duration=1e3",
                "-o",
                str(tmp_path / "run"),
            ]
        )
        == 0
    )
    assert (tmp_path / "run" / "responses.png").is_file()
    # the start is perfectly plastic: the fit adds no brick, discover does
    assert main(["behaviour", "fit", str(start), str(tmp_path / "tension.csv"), "--free", "R0",
                 "-o", str(tmp_path / "fit")]) == 0  # fmt: skip
    assert (tmp_path / "fit" / "law.yaml").is_file()
    assert (
        main(
            [
                "behaviour",
                "discover",
                str(tmp_path / "tension.csv"),
                "--moves",
                "plasticity,voce,linear",
                "-o",
                str(tmp_path / "found"),
                "--json",
            ]
        )
        == 0
    )
    found = Behaviour.from_config(
        __import__("yaml").safe_load((tmp_path / "found" / "law.yaml").read_text())["bricks"]
    )
    assert cb.structure(found) == "elastic + mechanism(R0, voce)"
    for name in ("law.json", "law.svg", "law.txt"):  # a configuration, a drawing, neither
        code = main(["behaviour", "export", str(tmp_path / "found" / "law.yaml"), "-o",
                     str(tmp_path / name)])  # fmt: skip
        assert code == (2 if name == "law.txt" else 0), name
    back = Behaviour.from_config(json.loads((tmp_path / "law.json").read_text())["bricks"])
    assert back.parameters() == pytest.approx(found.parameters())
    assert (tmp_path / "law.svg").read_text().startswith("<svg")
    assert main(["behaviour", "show", "spring(1) - piston(2)"]) == 2


# -- the page of the documentation --------------------------------------------------------

DOCS = __import__("pathlib").Path(__file__).resolve().parents[1] / "docs"


@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_page_lists_every_brick_and_move():
    """The page of the behaviours of bricks (docs/bricks.md) has a row for each brick of
    the tables and for each move of the search."""
    from morphogen.behaviours import bricks

    page = (DOCS / "bricks.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\|[^|]*\| `(\w+)`", page, flags=re.M))
    for table in (bricks.CRITERIA, bricks.FLOWS, bricks.ISOTROPIC, bricks.KINEMATIC):
        assert set(table) <= rows, set(table) - rows
    moves = set(re.findall(r"^\| `(\w+)` \|", page, flags=re.M))
    assert set(cb.MOVES) <= moves, set(cb.MOVES) - moves


@pytest.mark.slow
@pytest.mark.skipif(not DOCS.is_dir(), reason="the documentation is in the repository")
def test_the_snippets_of_the_page_run(tmp_path, monkeypatch):
    """The Python snippets of docs/bricks.md, one after another in one session."""
    monkeypatch.chdir(tmp_path)
    page = (DOCS / "bricks.md").read_text(encoding="utf-8")
    namespace: dict = {"__name__": "bricks"}
    for block in re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S):
        exec(compile(block, "bricks.md", "exec"), namespace)
    assert namespace["fit"].error < 1e-6
    assert namespace["again"].values[-1] == pytest.approx(namespace["measured"].values[-1])
    series, maxwell = namespace["series"], namespace["maxwell"]  # Burgers' Prony series
    assert series.shear_inf == 0.0  # a fluid: a branch per term, in shear and in bulk
    assert len(maxwell.branches) == len(series.shear) + len(series.bulk) == 4
    assert (tmp_path / "tension.csv").is_file()
